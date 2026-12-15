"""동일한 ES 반환 슬롯 예산으로 검색하고 pilot/evaluate.py용 JSONL을 만든다."""
import argparse
from copy import deepcopy
from datetime import date
import json
from pathlib import Path
from time import perf_counter
from threading import Lock

from gemma_es.config import ROOT, load_config
from gemma_es.direct import DirectEngine
from gemma_es.direct_validator import DirectError
from gemma_es.dsl import access_filters
from gemma_es.engine import SearchEngine
from gemma_es.planner import check_query, today
from gemma_es.transport import AccessDenied
from gemma_es.verify import verify_candidates
from pilot.evaluate import records, valid_id


def allocate(preview, budget):
    unique = [r for r in preview["requests"] if r not in preview["reused_routes"]]
    if budget < len(unique):
        raise ValueError("검색 경로 수보다 슬롯 예산이 작습니다.")
    n, extra = divmod(budget, len(unique))
    return {route: n + (i < extra) for i, route in enumerate(unique)}


class _Meter:
    """병렬 실행 중 클라이언트에 도달한 시도만 센다. 실패한 임베딩 뒤에는 ES 호출이 없다."""
    def __init__(self, client):
        self.client = client
        self.lock = Lock()
        self.calls = dict(chat=0, embed=0, search=0)

    def _call(self, name, *args):
        with self.lock:
            self.calls[name] += 1
        return getattr(self.client, name)(*args)

    def chat(self, *args):
        return self._call("chat", *args)

    def embed(self, text):
        return self._call("embed", text)

    def search(self, body):
        return self._call("search", body)


class PilotEngine(SearchEngine):
    """계획 확정 후 물리 요청별 size와 k를 제한. 인스턴스당 한 질의만 실행."""
    def _fetch(self, route, template, text):
        body = deepcopy(template)
        size = self.slots[route]
        body["size"] = size
        if "knn" in body:
            body["knn"]["k"] = size
        result, dt = super()._fetch(route, body, text)
        if len(result["hits"]["hits"]) > size:
            raise RuntimeError("요청 크기를 초과한 응답")
        return result, dt


class DirectPilot(PilotEngine, DirectEngine):
    """동일한 PilotEngine의 물리 요청 예산과 DirectEngine의 생성·검증 경로를 조합한다."""


def docid(hit):
    return hit["_index"] + "/" + hit["_id"]


def run_arm(cfg, client, qid, query, ref, arm, *, mode="hybrid", pool=40, k=10,
            verify=False, check_depth=10, user_filters=None, offline=False):
    """계획 오류는 원문으로 폴백하고 명시한다. 권한 오류와 전체 검색 실패는 전파한다."""
    if arm == "direct" and mode not in ("bm25", "hybrid"):
        raise ValueError("direct는 bm25 또는 hybrid에서만 비교합니다.")
    if arm not in ("raw", "single", "planned", "direct") or not 1 <= k <= pool <= cfg["window"]:
        raise ValueError("시스템 이름 또는 후보 예산 오류. 1 ≤ k ≤ pool ≤ window")
    if check_depth not in (10, 20):
        raise ValueError("검증 깊이는 10 또는 20")
    params = dict(cfg, top_k=pool)
    if arm == "single":
        params["max_goals"] = 1
    engine = (DirectPilot if arm == "direct" else PilotEngine)(params, client)
    meter = _Meter(engine.clients)
    engine.clients = meter
    check_query(query)
    access_filters(params, user_filters)
    start = perf_counter()
    plan, failure = None, None
    reason = None
    if arm != "raw":
        try:
            plan = engine.plan(query, as_of=ref)
        except (AccessDenied, PermissionError):
            raise
        except (ValueError, RuntimeError, OSError, RecursionError) as err:
            failure = type(err).__name__
            reason = err.code if isinstance(err, DirectError) else None
    opts = dict(as_of=ref, mode=mode, plan=plan, raw=plan is None, user_filters=user_filters)
    engine.slots = allocate(engine.preview(query, **opts), pool)
    out = engine.search(query, **opts)
    hits = out["hits"]
    ids = [docid(h) for h in hits]
    counts = {r: out["route_counts"].get(r, 0) for r in engine.slots}
    if len(ids) > sum(counts.values()) or set(counts) & set(out["reused_routes"]):
        raise RuntimeError("물리 요청 집계 오류")
    elapsed = round((perf_counter() - start) * 1000, 2)
    row = dict(qid=qid, system=arm, candidates=ids, ranked=ids[:k], latency_ms=elapsed,
               requested_slots=sum(engine.slots.values()), returned_slots=sum(counts.values()),
               searches=meter.calls["search"], llm_calls=meter.calls["chat"], embedding_calls=meter.calls["embed"],
               status="fallback_raw" if failure else out["status"])
    rows = [row]
    trace = dict(qid=qid, system=arm, mode=mode, offline=offline, as_of=ref.isoformat(),
                 plan_failure=failure, status=row["status"], issues=out["issues"],
                 warnings=out["warnings"], unresolved=out["has_unresolved"],
                 verification=out["verification"], request_sizes=engine.slots,
                 returned=counts, reused=out["reused_routes"],
                 goals=[{key: g[key] for key in ("id","own_state","own_count","baseline_only",
                                                "verify_required")} for g in out["goals"]],
                 recovery_only=[docid(h) for h in out["recovery_hits"] if docid(h) not in ids])
    if arm == "direct":
        trace["rejection_code"] = reason
    if verify and arm == "planned":
        # 비교 대상 두 행은 같은 검색, 같은 구간의 원문을 공유. 재정렬만 달라진다.
        result = verify_candidates(dict(out, hits=hits[:check_depth]), query, engine.clients.chat,
                                   text_fields=list(cfg["text_fields"]), max_calls=check_depth//5, batch_size=5)
        after = [docid(h) for h in result["ranked"]] + ids[check_depth:]
        if sorted(after) != sorted(ids):
            raise RuntimeError("검증 단계에서 문서 집합이 변경됐습니다.")
        revised = dict(row, system="planned_checked", ranked=after[:k],
                       llm_calls=meter.calls["chat"],
                       latency_ms=round((perf_counter() - start) * 1000, 2))
        rows.append(revised)
        if result["issues"]:
            revised["check_status"] = "incomplete"
        else:
            revised["check_status"] = "reviewed" if result["decisions"] else "not_run"
        trace["check"] = dict(status=revised["check_status"], depth=check_depth, calls=result["calls"], issues=result["issues"],
            changed=after[:k] != ids[:k],
            verdicts=[{"doc":docid(d), "goal":d["goal"],
                       "checks":[c["verdict"] for c in d["checks"]]} for d in result["decisions"]])
    return rows, trace


def fixtures(*, with_single=False):
    from gemma_es.demo import examples, Offline

    direct = json.loads((ROOT/"examples/direct.json").read_text(encoding="utf-8"))
    single = (ROOT/"examples/single_compare.json").read_text(encoding="utf-8")

    class Stub(Offline):
        def chat(self, system, user):
            data = json.loads(user)
            if data.get("output") == "es_query":
                return json.dumps(direct[self.name], ensure_ascii=False)
            if with_single and self.name == "compare" and data.get("max_goals") == 1:
                return single
            if "items" not in data:
                return super().chat(system, user)
            # 고정 응답으로 순서 변경과 인용 검증만 시험. 실제 의미 판단의 성능 측정이 아니다.
            items = []
            for entry in data["items"]:
                body = entry["fields"].get("body", "")
                decision = {"온도 알람 리셋 실패 후 보드 교체 해결": "supported",
                            "온도 알람 리셋 성공": "contradicted"}.get(body, "unknown")
                if "리셋 이외" not in data["query"]:
                    decision = "unknown"
                item = {"verdict": decision, "field": "body" if decision != "unknown" else "",
                        "quote": body if decision != "unknown" else ""}
                items.append({"id": entry["id"], "checks": [item] * len(entry["checks"])})
            return json.dumps({"items": items}, ensure_ascii=False)

    for name, case in examples().items():
        client = Stub(case)
        client.name = name
        yield name, case["query"], client


def read_input(path):
    seen = set()
    for item, where in records(path):
        qid = item.get("qid")
        if set(item) != {"qid", "query"} or not valid_id(qid) or qid in seen:
            raise ValueError(f"{where}: 고유 qid와 query만 입력하세요.")
        check_query(item["query"])
        seen.add(qid)
        yield qid, item["query"], None
    if not seen:
        raise ValueError("질문이 없습니다.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--input", type=Path, help="사내 질문 JSONL. 실제 서버를 호출합니다.")
    cli.add_argument("--config", default="config.json")
    cli.add_argument("--mode", choices=["hybrid", "bm25", "dense"], default="hybrid")
    cli.add_argument("--as-of", type=date.fromisoformat)
    cli.add_argument("--pool-k", type=int, default=40)
    cli.add_argument("--k", type=int, default=10)
    cli.add_argument("--include-single", action="store_true", help="단일 목적 별도 계획")
    cli.add_argument("--include-direct", action="store_true", help="네이티브 DSL 생성 방식 추가")
    cli.add_argument("--controlled", action="store_true", help="네 방식의 순수 어휘 검색 비교. hybrid면 공통 Dense 결합도 별도 출력")
    cli.add_argument("--audit-plans", action="store_true", help="로컬 진단에 검증된 계획과 권한 절을 뺀 어휘 DSL을 남깁니다. 질의 내용 포함")
    cli.add_argument("--snapshot", help="고정한 색인·분석기·모델 버전 식별자. 해시만 보관")
    cli.add_argument("--gold-sha256", help="정답 JSONL의 사전 고정 SHA-256. 검색에는 정답을 전달하지 않습니다")
    cli.add_argument("--verify", action="store_true", help="선택 분해 결과에만 본문 검증을 추가합니다.")
    cli.add_argument("--check-depth", type=int, choices=(10,20), default=10, help="--verify 검토 범위. 10건 최대 2회, 20건 최대 4회")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if not args.controlled and (args.audit_plans or args.snapshot is not None or args.gold_sha256 is not None):
        cli.error("검수용 계획 저장과 버전 고정은 --controlled에서만 지원합니다.")
    if args.gold_sha256 is not None:
        args.gold_sha256 = args.gold_sha256.lower()
        if len(args.gold_sha256) != 64 or set(args.gold_sha256) - set("0123456789abcdef"):
            cli.error("--gold-sha256은 64자리 16진수여야 합니다.")
    if args.snapshot is not None and not args.snapshot.strip():
        cli.error("--snapshot은 비어 있을 수 없습니다.")
    if args.mode == "dense" and (args.include_direct or args.controlled):
        cli.error("직접 생성한 DSL의 비교에는 bm25 또는 hybrid가 필요합니다.")
    if args.controlled and args.verify:
        cli.error("--controlled는 본문 검증 전의 검색만 평가합니다.")
    if args.demo:
        from gemma_es.demo import example_config, REF, ACL
        if args.as_of and args.as_of != REF:
            cli.error("합성 자료는 2026-12-15 및 고정 계획만 지원합니다.")
        cfg, ref, acl, items = example_config(), REF, ACL, fixtures(with_single=args.include_single or args.controlled)
        cfg["window"] = 50
    else:
        cfg, ref, acl, items = load_config(args.config), args.as_of or today(), None, read_input(args.input)
    if not 1 <= args.k <= args.pool_k <= cfg["window"]:
        cli.error("1 ≤ k ≤ pool-k ≤ window 조건을 확인하세요.")
    items = list(items)
    access_filters(cfg, acl)
    if args.controlled:
        from pilot.controlled import run_comparison
        run_comparison(cfg, items, ref, acl, args, allocate)
        return
    arms = ["raw", "single", "planned"] if args.include_single else ["raw", "planned"]
    if args.include_direct:
        arms.append("direct")
    args.out.mkdir(parents=True, exist_ok=False)
    flagged = 0
    with (args.out / "runs.jsonl").open("x", encoding="utf8") as dst, \
         (args.out / "diagnostics.jsonl").open("x", encoding="utf8") as diag:
        for qid, query, client in items:
            for arm in arms:
                rows, log = run_arm(cfg, client, qid, query, ref, arm, mode=args.mode,
                                    pool=args.pool_k, k=args.k, verify=args.verify,
                                    check_depth=args.check_depth, user_filters=acl, offline=args.demo)
                for row in rows:
                    print(json.dumps(row, ensure_ascii=False), file=dst, flush=True)
                print(json.dumps(log, ensure_ascii=False), file=diag, flush=True)
                if log["status"] in ("partial", "fallback_raw") or log["warnings"] or log.get("check",{}).get("issues"):
                    flagged += 1
    print(f"{'모의' if args.demo else '실서버'} 질문 {len(items)}건, 검토 필요 {flagged}개 실행. {args.out}")
    print(f"채점 시 --baseline raw --pool-k {args.pool_k} --k {args.k} 사용")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(f"실험 중단. 미완성 출력은 채점하지 마세요. {exc}")
