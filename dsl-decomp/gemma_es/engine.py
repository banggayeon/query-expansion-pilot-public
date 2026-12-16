"""원문 검색을 먼저 발행하고, Gemma의 각 목적별 검색은 별도 후보 집합에서 결합한다."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from itertools import zip_longest
from time import perf_counter

from .concepts import concept_index, expand_rank
from .config import validate_config
from .dsl import access_filters, fill_vector, requests_for, resolve
from .fusion import _hits, fuse
from .planner import PlanError, check_query, messages, parse_response, today
from .transport import AccessDenied, Clients


def _merge(groups, limit):
    """목적별 RRF 순위를 돌아가며 읽는다. 동일 문서는 한 번만 반환한다."""
    docs = {}
    for row in zip_longest(*(ranked for _, ranked in groups)):
        for (name, _), hit in zip(groups, row):
            if hit is None:
                continue
            key = hit["_index"], hit["_id"]
            if key not in docs:
                if len(docs) == limit:
                    continue
                docs[key] = {"_index": key[0], "_id": key[1], "_source": hit["_source"], "goals": {}}
            docs[key]["goals"][name] = {"rrf_score": hit["rrf_score"], "ranks": hit["ranks"]}
    return list(docs.values())


def _rank_goal(cfg, bucket, goal, number):
    """필터만 적용한 결과의 임의 순위가 벡터 순위를 덮어쓰지 않도록 한다."""
    if not bucket:
        return []
    key = f"bm25:{number}"
    dense = f"dense:{number}"
    if key in bucket and dense in bucket and bucket[dense]["hits"]["hits"]:
        lexical = bucket[key]["hits"]["hits"]
        if goal["rank"] is None or all(hit.get("_score") == 0 for hit in lexical):
            other = {r: hits for r, hits in bucket.items() if r != key}
            primary = fuse(cfg, other)
            seen = {(h["_index"], h["_id"]) for h in primary}
            for hit in fuse(cfg, {key: bucket[key]}):
                if (hit["_index"], hit["_id"]) not in seen:
                    hit["rrf_score"] = 0
                    primary.append(hit)
            return primary[:cfg["top_k"]]
    return fuse(cfg, bucket)


def _reason(exc):
    # 외부 SDK가 반환하는 오류 문자열에는 URL이나 질의 원문이 있을 수 있다.
    if isinstance(exc, PlanError):
        return str(exc)
    return type(exc).__name__


def _plan_warnings(plan, cfg):
    """검증을 마친 계획에서 부정 범위가 넓어질 수 있는 match의 위치만 알린다."""
    warnings = []

    def walk(node, path, negative=False):
        if (not negative and "match" in node and "field" not in node
                and len(cfg["text_fields"]) > 1 and node.get("operator") == "and"
                and len(node["match"].split()) > 1):
            warnings.append({"code":"same_field_and", "path":path, "operator":"and",
                             "message":"한 필드에 모든 단어가 필요합니다. 제목과 본문에 나뉘어도 된다면 단어별 must로 분리하세요."})
        if "match" in node and negative:
            op = node.get("operator", "or")
            if op == "or" or len(node["match"].split()) > 1:
                message = (
                    "must_not 아래 match의 OR는 분석된 토큰 하나만 겹쳐도 해당 절이 일치합니다. "
                    "예컨대 ‘점검 예정’ 때문에 ‘점검 완료’까지 제외될 수 있습니다."
                    if op == "or" else
                    "must_not 아래 match의 AND는 단어의 순서와 간격을 무시합니다. "
                    "예컨대 ‘점검 예정’ 때문에 ‘점검 완료 후 교체 예정’도 제외될 수 있습니다."
                )
                warnings.append({"code": "must_not_match", "path": path, "operator": op,
                                 "message": message + " 구문 제외라면 match_phrase와 slop=0을 사용하세요."})
        for clause in ("must", "should", "filter", "must_not"):
            for i, child in enumerate(node.get(clause, [])):
                walk(child, f"{path}.{clause}[{i}]", negative != (clause == "must_not"))

    for i, goal in enumerate(plan["goals"]):
        for field in ("scope", "rank"):
            walk(goal[field], f"goals[{i}].{field}")
    return warnings


def _ids(hits):
    return [{"_index": h["_index"], "_id": h["_id"]} for h in hits]


class SearchEngine:
    _messages = staticmethod(messages)
    _requests = staticmethod(requests_for)

    def _compile(self, query, plan, ref):
        goals = resolve(self.cfg, query, plan, ref)
        warnings = _plan_warnings(plan, self.cfg)
        for goal in goals:
            self._expand(goal, query, warnings)
        return goals, warnings

    def _expand(self, goal, query, warnings):
        rank = expand_rank(self.cfg, query, goal["rank"], self.concepts, warnings,
                           scope=goal.get("scope"))
        if rank is not goal["rank"]:
            goal["rank"] = rank
            goal["expanded"] = True

    def __init__(self, cfg, clients=None):
        validate_config(cfg)
        self.cfg = deepcopy(cfg)
        self.concepts = concept_index(self.cfg.get("concept_groups", []))
        self.clients = clients if clients is not None else Clients(self.cfg)

    def plan(self, query, *, as_of=None):
        ref = as_of or today()
        answer = self.clients.chat(*self._messages(self.cfg, query, ref))
        plan = parse_response(answer)
        self._compile(query, plan, ref)
        return plan

    def preview(self, query, *, as_of=None, mode="hybrid", user_filters=None, plan=None, raw=False):
        """ES와 임베딩을 호출하지 않는다. 계획 파일을 주면 Gemma도 호출하지 않는다."""
        return self._pipeline(query, as_of, mode, user_filters, plan, raw, True, None)

    def search(self, query, *, as_of=None, mode="hybrid", user_filters=None, plan=None,
               raw=False, debug=False):
        with ThreadPoolExecutor(max_workers=4) as pool:
            return self._pipeline(query, as_of, mode, user_filters, plan, raw, debug, pool)

    def _fetch(self, route, template, text):
        begin = perf_counter()
        body = deepcopy(template)
        if text is not None:
            fill_vector(body, self.clients.embed(text), self.cfg["vector_dims"])
        result = self.clients.search(body)
        _hits(route, result)
        return result, round(1000 * (perf_counter() - begin), 2)

    def _pipeline(self, query, as_of, mode, user_filters, plan, raw, debug, pool):
        begin = perf_counter()
        cfg, ref = self.cfg, as_of or today()
        check_query(query)
        acl = access_filters(cfg, user_filters)
        if raw and plan is not None:
            raise ValueError("원문 모드와 계획 파일은 함께 사용할 수 없습니다.")
        requests, inputs, futures, issues, times = {}, {}, {}, {}, {}
        reused = {}

        def schedule(number, text, scope=None, rank=None):
            bodies, embeddings = self._requests(cfg, acl, mode, number, text, scope, rank)
            inputs.update(embeddings)
            for route, template in bodies.items():
                # 미리보기에서도 실제로 공유될 요청과 최초 발행 경로를 표시한다.
                previous = next((r for r in requests if requests[r] == template
                                 and inputs.get(r) == inputs.get(route)), None)
                requests[route] = template
                if previous:
                    reused[route] = previous
                if pool is not None:
                    futures[route] = (futures[previous] if previous else
                                      pool.submit(self._fetch, route, template, inputs.get(route)))

        # 외부에서 지정한 계획은 첫 요청을 발행하기 전에 검증한다.
        goals, warnings = self._compile(query, plan, ref) if plan is not None else ([], [])
        # 원문에 모델이 추정한 조건을 적용하지 않는다.
        schedule(0, query)
        if not raw:
            if plan is None:
                start = perf_counter()
                try:
                    plan = parse_response(self.clients.chat(*self._messages(cfg, query, ref)))
                    goals, warnings = self._compile(query, plan, ref)
                except (PermissionError, AccessDenied):
                    raise
                except (PlanError, RuntimeError, ValueError, OSError, RecursionError) as exc:
                    if pool is None:
                        raise
                    issues["planner"] = _reason(exc)
                    plan = None
                times["planner"] = round(1000 * (perf_counter() - start), 2)
            for i, g in enumerate(goals, 1):
                schedule(i, g["need"], g["scope"], g["rank"])

        verification = "no_plan" if plan is None else (
            "pending" if any(g["verify"] for g in goals) else "not_requested")
        out = {"candidate_only": True, "mode": mode, "as_of": ref.isoformat(), "plan": plan,
               "reused_routes": reused, "warnings": warnings,
               "verification": verification, "has_unresolved": bool(plan and plan.get("unresolved"))}
        if self.concepts and not raw and mode != "dense":
            out["concept_expanded_goals"] = [g["id"] for g in goals if g.get("expanded")]
        if debug:
            out.update(requests=requests, embedding_inputs=inputs)
        if pool is None:
            return out
        results = {}
        for route, task in futures.items():
            try:
                results[route], times[route] = task.result()
            except (PermissionError, AccessDenied):
                raise
            except (RuntimeError, ValueError, OSError) as exc:
                issues[route] = _reason(exc)
        if not results:
            raise RuntimeError("모든 검색 경로 실패. 연결, 인증, 필드와 차원을 확인하세요. " + str(issues))

        def subset(n):
            return {r: v for r, v in results.items() if r.endswith(f":{n}")}

        baseline = subset(0)
        recovery = fuse(cfg, baseline) if baseline else []
        groups = []
        summaries = []
        for i, g in enumerate(goals, 1):
            bucket = subset(i)
            # own_count 는 목적별 경로의 합집합 크기이며 top_k 이전에 중복을 제거한다.
            own_count = len({(h["_index"], h["_id"]) for v in bucket.values() for h in v["hits"]["hits"]})
            own_state = "failed" if not bucket else "retrieved" if own_count else "empty"
            own_ranked = _rank_goal(cfg, bucket, g, i)
            # 공통 제약이 없고 목적이 하나인 경우에만 원문 결과를 함께 결합한다.
            if len(goals) == 1 and g["scope"] is None and baseline:
                bucket.update(baseline)
                ranked = _rank_goal(cfg, bucket, g, i)
            else:
                ranked = own_ranked
            groups.append((g["id"], ranked))
            summaries.append({"id": g["id"], "scoped": g["scope"] is not None,
                              "own_state": own_state, "own_count": own_count, "own_top": _ids(own_ranked),
                              "baseline_only": bool(ranked) and not own_count,
                              "verify_required": bool(g["verify"]),
                              "state": ("failed" if not bucket else "empty" if not ranked else "retrieved"),
                              "top": _ids(ranked)})
        hits = _merge(groups, cfg["top_k"])
        for summary in summaries:
            summary["selected"] = sum(summary["id"] in h["goals"] for h in hits)
            if not summary["selected"] and summary["state"] == "retrieved":
                summary["state"] = "not_selected"
        if raw:
            hits, recovery = recovery, []
            status = "partial" if issues else "raw"
        elif plan is None:
            status = "fallback"
        elif issues or plan.get("unresolved") or any(s["state"] != "retrieved" or s["baseline_only"]
                                                 for s in summaries):
            status = "partial"
        else:
            status = "ok"
        empty_sources = sum(not h["_source"] for h in hits)
        if empty_sources:
            out["warnings"].append({"code":"empty_source", "count":empty_sources,
                                    "message":"원문이 비었습니다. source_fields와 원문 저장 설정을 확인하세요."})
        times["total"] = round(1000 * (perf_counter() - begin), 2)
        out.update(status=status, issues=issues, durations_ms=times, goals=summaries,
                   route_counts={r: len(v["hits"]["hits"]) for r, v in results.items()},
                   hits=hits, recovery_hits=recovery)
        return out
