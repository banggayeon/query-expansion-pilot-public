"""네트워크를 사용하지 않는 재현용 예제. 모델 출력과 질의 벡터는 고정한다."""
import json
from datetime import date
from .config import ROOT, load_config
from .engine import SearchEngine

REF = date(2026, 12, 15)
ACL = [{"term": {"tenant": "a"}}]


def examples():
    return json.loads((ROOT / "examples/cases.json").read_text(encoding="utf-8"))


class Offline:
    def __init__(self, case):
        from tests.mini_index import MiniIndex
        self.index = MiniIndex(json.loads((ROOT / "examples/documents.json").read_text(encoding="utf-8")))
        self.case = case
        self.vectors = {case["query"]: case["vector"]}
        for g, vec in zip(case["plan"]["goals"], case["goal_vectors"], strict=True):
            self.vectors[g["need"]] = vec

    def chat(self, system, user):
        if json.loads(user)["query"] != self.case["query"]:
            raise ValueError("데모 질의 불일치")
        return json.dumps(self.case["plan"], ensure_ascii=False)

    def embed(self, text):
        return self.vectors[text]

    def search(self, body):
        return self.index.search(body)


def example_config():
    cfg = load_config(ROOT / "config.example.json")
    cfg.update(vector_dims=3, require_user_filters=True, top_k=4, window=10)
    return cfg


def demo(name, mode="hybrid", debug=False, raw=False):
    case = examples()[name]
    engine = SearchEngine(example_config(), Offline(case))
    out = engine.search(case["query"], as_of=REF, mode=mode, user_filters=ACL, debug=debug, raw=raw)
    if debug:
        return out
    return {"offline": True, "query": case["query"], "status": out["status"],
            "issues": out["issues"], "route_counts": out["route_counts"],
            "goals": out["goals"], "hits": [h["_id"] for h in out["hits"]],
            "recovery_ids": [h["_id"] for h in out["recovery_hits"]]}


def trial(client, debug=False):
    """실제 Gemma만 호출한다. 합성 필드로 계획을 받고 scope의 일부 필요조건을 검사한다."""
    from .dsl import resolve
    from .planner import PlanError
    from .transport import AccessDenied

    cfg = example_config()
    engine = SearchEngine(cfg, client)
    results, issues = {}, {}
    for name, case in examples().items():
        try:
            plan = engine.plan(case["query"], as_of=REF)
            goals = resolve(cfg, case["query"], plan, REF)
        except (AccessDenied, PermissionError):
            raise
        except (RuntimeError, ValueError, OSError) as exc:
            issues[name] = str(exc) if isinstance(exc, PlanError) else type(exc).__name__
            results[name] = {"valid": False}
            continue
        # 임의로 생성된 의미 문장에 정답 벡터를 배정하지 않는다. scope만 실행한다.
        index = Offline(case).index
        sets = []
        for g in goals:
            filters = ACL + ([g["scope"]] if g["scope"] else [])
            selected = index.search({"query": {"bool": {"filter": filters}}, "size": 100})
            sets.append({h["_id"] for h in selected["hits"]["hits"]})
        if name == "constraints":
            ok = len(sets) == 1 and sets[0] == {"N1", "N2"}
        elif name == "compare":
            ok = (len(sets) == 2 and any("V1" in s and "V2" not in s and "H1" not in s for s in sets)
                  and any("H1" in s and "H2" not in s and "V1" not in s for s in sets))
        else:
            ok = len(sets) == 1 and "R1" in sets[0] and bool(goals[0]["verify"])
        results[name] = {"valid": True, "goal_count": len(goals), "scope_check": ok,
                         "unresolved": bool(plan["unresolved"])}
        if debug:
            results[name].update(plan=plan, matching_ids=[sorted(s) for s in sets])
        if not ok or plan["unresolved"]:
            issues[name] = "check_plan"
    return {"synthetic": True, "live_chat_only": True, "cases": results, "issues": issues}
