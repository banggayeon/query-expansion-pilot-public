"""직접 생성 방식. ES query를 불투명한 하나의 절로 유지하고 실행 정책만 추가한다."""
import json
from pathlib import Path

from .direct_validator import validate_direct
from .dsl import requests_for
from .engine import SearchEngine
from .planner import check_query

PROMPT = Path(__file__).with_name("prompts") / "direct_ko.txt"


def messages(cfg, query, ref):
    check_query(query)
    metadata = {s["path"]: {k: s[k] for k in ("type", "description", "pattern") if k in s}
                for s in cfg["fields"].values() if s["prefilter"]}
    data = {"query": query, "today_kst": ref.isoformat(), "fields": metadata,
            "text_fields": cfg["text_fields"], "output": "es_query"}
    return PROMPT.read_text(encoding="utf-8").strip(), json.dumps(data, ensure_ascii=False)


def _has_restriction(node):
    """어휘 점수 절 안의 필드 제약·제외는 OR 바깥으로 꺼내지 않는다."""
    kind, opts = next(iter(node.items()))
    if kind == "bool":
        if "filter" in opts or "must_not" in opts:
            return True
        for k in ("must", "should"):
            group = opts.get(k, [])
            if any(_has_restriction(x) for x in (group if isinstance(group, list) else [group])):
                return True
        return False
    if kind == "dis_max":
        return any(_has_restriction(x) for x in opts["queries"])
    return kind not in ("match", "multi_match", "match_phrase")


def _dense_filter(native, warnings):
    if "bool" not in native:
        return native if _has_restriction(native) else None
    b = native["bool"]
    rest = {k:b[k] for k in ("must", "should") if k in b}
    if _has_restriction({"bool": rest}):
        warnings.append({"code": "full_query_knn_filter", "path": "query.bool"})
        return native
    hard = {k:b[k] for k in ("filter", "must_not") if k in b}
    return {"bool": hard} if hard else None


class DirectEngine(SearchEngine):
    """모델 응답은 단일 네이티브 query다. B의 resolve()를 호출하지 않는다."""
    _messages = staticmethod(messages)

    def _compile(self, query, plan, ref):
        warnings = validate_direct(self.cfg, query, plan)
        native = plan["query"]
        # 아래 항목은 v2의 실행 경로 번호와 결합 규칙을 재사용하기 위한 내부 메타데이터다.
        return [{"id":"g1", "need":query, "rank":native, "verify":[],
                 "scope":_dense_filter(native, warnings)}], warnings

    @staticmethod
    def _requests(cfg, acl, mode, number, text, scope, rank):
        # ES의 기본 should 의미를 바꾸지 않도록 원본 노드에는 ACL을 주입하지 않는다.
        bodies, inputs = requests_for(cfg, acl, mode, number, text, None, rank)
        if scope and mode != "bm25":
            bodies[f"dense:{number}"]["knn"]["filter"] = {"bool":{"filter":[*acl, scope]}}
        return bodies, inputs
