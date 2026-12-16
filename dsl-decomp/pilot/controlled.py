"""직접/중간 표현 비교용 통제 실험. 서비스의 원문 복구와 목적별 벡터 재작성은 끈다."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
import json
from time import perf_counter

from gemma_es.direct import DirectEngine
from gemma_es.direct_validator import DirectError
from gemma_es.dsl import access_filters
from gemma_es.engine import SearchEngine, _merge
from gemma_es.fusion import fuse
from gemma_es.planner import check_query
from gemma_es.transport import AccessDenied
from pilot import run_contract


ARMS = ("raw", "direct", "single", "planned")


def _ids(hits):
    return [h["_index"] + "/" + h["_id"] for h in hits]


def _review(view, access):
    """검증된 계획과 어휘 절만 복사한다. 실제 요청의 서버 권한 조건은 수정하지 않는다."""
    queries = {}
    for route, body in view["requests"].items():
        query = deepcopy(body["query"])
        outer = query["bool"]
        filters = outer.get("filter", [])
        if filters[:len(access)] != access:
            raise RuntimeError("예상하지 못한 권한 필터 구조")
        if len(filters) > len(access):
            outer["filter"] = filters[len(access):]
        else:
            outer.pop("filter", None)
        queries[route] = {"query": query}
    return {"plan": view["plan"], "dsl": queries}


def _fetch(engine, name, body, text, size):
    req = {**body, "size": size}
    if "knn" in req:
        req["knn"] = {**req["knn"], "k": size}
    response, elapsed = engine._fetch(name, req, text)
    if len(response["hits"]["hits"]) > size:
        raise RuntimeError("요청 크기를 초과한 응답")
    return response, elapsed


def _common_dense(cfg, client, query, ref, acl, size):
    # 후보 비교 전용. 사용자 접근 조건만 적용한 동일한 원문 목록을 네 방식에 공유한다.
    engine = SearchEngine(cfg, client)
    view = engine.preview(query, raw=True, mode="dense", as_of=ref, user_filters=acl)
    return _fetch(engine, "dense:0", view["requests"]["dense:0"],
                  view["embedding_inputs"]["dense:0"], size)


def _lexical(engine, view, slots):
    """복구 경로를 제거한 후 고유 물리 요청마다 한 번만 실행한다."""
    with ThreadPoolExecutor(max_workers=3) as executor:
        tasks = {r: executor.submit(_fetch, engine, r, view["requests"][r], None, n)
                 for r, n in slots.items()}
        results, errors = {}, {}
        for r, task in tasks.items():
            try:
                results[r] = task.result()[0]
            except (AccessDenied, PermissionError):
                raise
            except (RuntimeError, OSError, ValueError) as exc:
                errors[r] = type(exc).__name__
    counts = {r: len(results[r]["hits"]["hits"]) if r in results else 0 for r in slots}
    groups = []
    for route, result in results.items():
        groups.append((route, fuse(engine.cfg, {route:result})))
    # 한 목적이면 ES 순서 유지. 여러 목적이면 v2의 교차 선택으로 어휘 순위 한 개를 만든다.
    routes = {name: _ids(results[name]["hits"]["hits"]) if name in results else []
              for name in slots}
    return _merge(groups, sum(slots.values())), counts, errors, routes


def _prepare(engine, query, ref, arm, acl):
    base = dict(as_of=ref, mode="bm25", user_filters=acl)
    if arm == "raw":
        return engine.preview(query, raw=True, **base)
    plan = engine.plan(query, as_of=ref)
    view = engine.preview(query, plan=plan, **base)
    # 원문과 똑같은 생성 쿼리도 생성 경로에 예산을 줘야 한다. 남은 요청끼리만 다시 비교한다.
    del view["requests"]["bm25:0"]
    seen = {}
    view["reused_routes"] = {}
    for r, body in view["requests"].items():
        previous = next((name for name, other in seen.items() if body == other), None)
        if previous:
            view["reused_routes"][r] = previous
        else:
            seen[r] = body
    return view


def _budget(cfg, pool, k, hybrid):
    lexical = pool - pool // 2 if hybrid else pool
    if not 1 <= k <= pool <= cfg["window"] or (hybrid and pool < 2):
        raise ValueError("후보 또는 최종 선택 예산 오류")
    if lexical < cfg.get("max_goals", 3):
        raise ValueError("어휘 예산이 최대 목적 수보다 작습니다. pool-k를 늘리세요.")


def compare_query(cfg, client, qid, query, ref, acl, *, pool, k, hybrid, offline, allocate,
                  audit_plans=False):
    """yield (실험 이름, evaluate 입력 행, 진단). 같은 질의에서 계획을 한 번만 확정한다."""
    check_query(query)
    access = access_filters(cfg, acl)
    _budget(cfg, pool, k, hybrid)
    cfg = dict(cfg, top_k=pool)
    dsize = pool // 2
    # 공통 기준선 호출 실패는 전체 비교를 중단한다. 모델에 검색 결과를 보내지 않는다.
    if hybrid:
        dense, dense_ms = _common_dense(cfg, client, query, ref, acl, dsize)
    for arm in ARMS:
        params = dict(cfg, max_goals=1) if arm == "single" else cfg
        engine = (DirectEngine if arm == "direct" else SearchEngine)(params, client)
        start = perf_counter()
        failure = None
        try:
            view = _prepare(engine, query, ref, arm, acl)
        except (AccessDenied, PermissionError):
            raise
        except (RuntimeError, OSError, ValueError, RecursionError) as exc:
            if arm == "raw":
                raise
            failure = exc.code if isinstance(exc, DirectError) else type(exc).__name__
            view = {"reused_routes": {}, "warnings": [], "has_unresolved": False}
        prep_ms = round((perf_counter() - start)*1000, 2)
        review = None if failure else _review(view, access)
        plan_hash = run_contract.digest(review["plan"]) if review else None
        dsl_hash = run_contract.digest(review["dsl"]) if review else None
        for mode in (("bm25", "hybrid") if hybrid else ("bm25",)):
            paired = mode == "hybrid"
            elapsed = perf_counter()
            slots, counts, errors, ranked = {}, {}, {}, []
            routes = {}
            if not failure:
                slots = allocate(view, pool - dsize if paired else pool)
                ranked, counts, errors, routes = _lexical(engine, view, slots)
                if arm == "raw" and errors:
                    raise RuntimeError("통제 실험의 원문 기준선 요청 실패")
            lexical_ids = _ids(ranked)
            # 잘못된 생성, ES 거부 등으로 어휘 요청이 전부 실패하면 Dense로 점수를 대신 얻지 않는다.
            used_dense = paired and not failure and len(errors) < len(slots)
            if used_dense:
                responses = {"bm25:0": {"hits":{"hits":ranked}}, "dense:0":dense}
                ranked = fuse(cfg, responses)
                slots["dense:0"] = dsize
                counts["dense:0"] = len(dense["hits"]["hits"])
            ids = _ids(ranked)
            partial = failure or errors or view["has_unresolved"] or any(
                not n for r,n in counts.items() if r.startswith("bm25:") and arm != "raw")
            status = "partial" if partial else ("raw" if arm == "raw" else "ok")
            # 각 행에 해당하는 논리적 비용과 실제 공유 호출을 구분한다.
            row = dict(controlled_version=3, qid=qid, system=arm, candidates=ids, ranked=ids[:k], status=status,
                       requested_slots=sum(slots.values()), returned_slots=sum(counts.values()),
                       searches=len(slots), llm_calls=int(arm != "raw"), embedding_calls=int(used_dense))
            trace = dict(qid=qid, system=arm, mode=mode, profile="controlled", offline=offline,
                         as_of=ref.isoformat(), plan_failure=failure, issues=errors, status=status,
                         warnings=view["warnings"], unresolved=view["has_unresolved"],
                         request_sizes=slots, returned=counts, reused=view["reused_routes"],
                         plan_sha256=plan_hash, dsl_sha256=dsl_hash, route_ids=routes,
                         lexical_ids=lexical_ids, dense_ids=_ids(dense["hits"]["hits"]) if used_dense else [],
                         lexical_candidates=len(lexical_ids), plan_shared=paired and arm != "raw",
                         dense_shared=used_dense, prepare_ms=prep_ms,
                         retrieval_ms=round((perf_counter()-elapsed)*1000,2),
                         common_dense_ms=dense_ms if paired else None)
            if audit_plans and review:
                trace["review"] = review
            if paired:
                trace["before_dense"] = lexical_ids
            # 공통 Dense의 물리 호출은 hybrid/raw에, 계획 호출은 각 bm25 행에 한 번만 귀속한다.
            shared_owner = int(paired and arm == "raw")
            trace["physical_calls"] = dict(chat=int(not paired and arm != "raw"),
                                           embed=shared_owner,
                                           search=len(slots) - int(used_dense) + shared_owner)
            yield mode, row, trace


def run_comparison(cfg, items, ref, acl, args, allocate):
    hybrid = args.mode == "hybrid"
    modes = ("bm25","hybrid") if hybrid else ("bm25",)
    _budget(cfg, args.pool_k, args.k, hybrid)
    items = list(items)
    access_filters(cfg, acl)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = run_contract.start(args.out, cfg, items, ref, acl, args)
    with ExitStack() as files:
        streams = {}
        for mode in modes:
            target = args.out / mode
            target.mkdir()
            streams[mode] = [files.enter_context((target/name).open("x",encoding="utf-8"))
                             for name in ("runs.jsonl","diagnostics.jsonl")]
        failures = 0
        for qid, query, client in items:
            for mode, row, diag in compare_query(cfg, client, qid, query, ref, acl, pool=args.pool_k,
                                                k=args.k, hybrid=hybrid, offline=args.demo, allocate=allocate,
                                                audit_plans=getattr(args, "audit_plans", False)):
                for obj, stream in zip((row,diag), streams[mode]):
                    obj["run_id"] = manifest["run_id"]
                    print(json.dumps(obj, ensure_ascii=False),file=stream,flush=True)
                failures += int(mode == "bm25" and bool(diag["plan_failure"]))
    run_contract.finish(args.out)
    print(f"통제 비교 {len(items)}문항 · 생성 실패 {failures}건 · {args.out} 내 {', '.join(modes)} 검증 완료")
