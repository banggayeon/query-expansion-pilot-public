"""Gemma의 제한된 질의 트리를 검증하면서 ES 8.15 query 절만 새로 만든다."""
import math
import re
from copy import deepcopy

from .config import validate_filters
from .planner import DATE_OPS, check_query, date_bounds, grounded, require, valid_text

CLAUSES = ("must", "should", "filter", "must_not")


def access_filters(cfg, user_filters=None):
    """권한 조건의 출처는 인증된 서버다. 모델이 덮어쓸 수 없다."""
    items = [] if user_filters is None else user_filters
    validate_filters(items)
    if cfg["require_user_filters"] and not items:
        raise PermissionError("필수 접근 조건이 없습니다.")
    return deepcopy(cfg["base_filters"] + items)


def strings(items, maximum):
    return isinstance(items, list) and len(items) <= maximum and all(valid_text(s, 300) for s in items)


class Resolver:
    """한 검색 목적의 scope(공통 제약)와 rank(어휘 전략)를 컴파일한다."""

    def __init__(self, cfg, query, ref):
        self.cfg, self.query, self.ref = cfg, query, ref
        self.nodes = 0

    def meta(self, obj):
        require(set(obj) == {"field", "op", "value"}, "메타데이터 키 오류")
        key, op, value = obj["field"], obj["op"], obj["value"]
        require(all(valid_text(x, 140) for x in (key, op, value)), "필드 또는 값 형식 오류")
        spec = self.cfg["fields"].get(key)
        require(spec and spec["prefilter"], "허용되지 않은 메타데이터 필드")
        require(grounded(value, self.query, self.query, spec["type"]), "원문에 없는 필드 값 또는 잘린 값")
        if spec["type"] == "keyword":
            require(op == "eq" and ("pattern" not in spec or re.fullmatch(spec["pattern"], value)),
                    "식별자 형식 또는 연산 오류")
            return {"term": {spec["path"]: value}}
        require(op in DATE_OPS, "날짜 연산 오류")
        return {"range": {spec["path"]: {**date_bounds(op, value, self.ref),
                                         "format": "strict_date_optional_time"}}}

    def text(self, obj, hard):
        phrase = "match_phrase" in obj
        name, arg, default = ("match_phrase", "slop", 0) if phrase else ("match", "operator", "or")
        require(set(obj) <= {name, arg, "field", "boost"}, "본문 검색 옵션 오류")
        value = obj[name]
        require(valid_text(value, 180), "본문 검색어 길이 또는 형식 오류")
        if hard:
            require(value in self.query, "필수 본문 구절은 원문에서 그대로 복사해야 합니다.")
            require("boost" not in obj, "scope는 점수를 계산하지 않습니다.")
        option = obj.get(arg, default)
        boost = obj.get("boost", 1)
        if phrase:
            require(type(option) is int and 0 <= option <= 10, "slop은 0~10 정수")
        else:
            require(option in ("or", "and"), "operator 오류")
        require(type(boost) in (int, float) and 0.1 <= boost <= 5, "boost 범위 오류")
        params = {"query": value, arg: option, "boost": boost}
        if "field" in obj:
            field = obj["field"]
            require(valid_text(field) and field in self.cfg["text_fields"], "허용되지 않은 본문 필드")
            return {name: {field: params}}
        return {"multi_match": {**params, "fields": weighted_fields(self.cfg),
                                "type": "phrase" if phrase else "best_fields"}}

    def node(self, obj, hard, depth=0):
        self.nodes += 1
        require(depth <= 5 and self.nodes <= 32, "질의가 너무 깊거나 조건이 많습니다.")
        require(isinstance(obj, dict) and obj, "빈 절 또는 잘못된 질의 노드")
        if "match" in obj or "match_phrase" in obj:
            return self.text(obj, hard)
        if "field" in obj:
            require(hard, "메타데이터는 scope에만 지정하세요.")
            return self.meta(obj)
        require(set(obj) <= {*CLAUSES, "minimum_should_match"}, "허용되지 않은 bool 키")
        result = {}
        for k in CLAUSES:
            if k not in obj:
                continue
            group = obj[k]
            require(isinstance(group, list) and len(group) <= 12, "절 목록은 최대 12개")
            if group:
                result[k] = [self.node(v, hard, depth + 1) for v in group]
        require(result, "비어 있는 bool")
        if "should" in result:
            other = "must" in result or "filter" in result
            if other:
                require("minimum_should_match" in obj, "필수 절과 should를 섞으면 최소 일치 수를 명시하세요.")
            minimum = obj.get("minimum_should_match", 1)
            low = 0 if other and not hard else 1
            require(type(minimum) is int and low <= minimum <= len(result["should"]),
                    "minimum_should_match 범위 오류")
            result["minimum_should_match"] = minimum
        else:
            require("minimum_should_match" not in obj, "should 없는 최소 일치 수")
        if not hard:
            require("must" in result or "should" in result or "filter" in result,
                    "rank에 긍정 조건이 필요합니다.")
        return {"bool": result}


def resolve(cfg, query, plan, ref):
    """완성된 각 goal은 독립적이다. 해석이 안 되는 순차 조건은 verify에 남긴다."""
    check_query(query)
    require(isinstance(plan, dict) and set(plan) == {"goals", "unresolved"}, "계획의 최상위 키 오류")
    require(strings(plan["unresolved"], 8), "unresolved 형식 오류")
    goals = plan["goals"]
    require(isinstance(goals, list) and 1 <= len(goals) <= cfg.get("max_goals", 3), "goals 개수 오류")
    compiled = []
    for i, g in enumerate(goals, 1):
        require(isinstance(g, dict) and set(g) == {"need", "scope", "rank", "verify"}, "goal 키 오류")
        require(valid_text(g["need"], 900) and strings(g["verify"], 8), "need 또는 verify 형식 오류")
        r = Resolver(cfg, query, ref)
        scope = None if g["scope"] == {} else r.node(g["scope"], True)
        rank = None if g["rank"] == {} else r.node(g["rank"], False)
        require(scope or rank, "검색 조건이 없습니다.")
        result = {"id": f"g{i}", "need": g["need"], "scope": scope, "rank": rank, "verify": g["verify"]}
        require(not any(old["scope"] == scope and old["rank"] == rank and old["need"] == g["need"]
                        for old in compiled), "중복 검색 목적")
        compiled.append(result)
    return compiled


def weighted_fields(cfg):
    return [f"{path}^{w}" for path, w in cfg["text_fields"].items()]


def requests_for(cfg, acl, mode, number, text, scope=None, rank=None):
    """0은 원문 전용이다. 사용자 권한은 scope의 OR/NOT 바깥에서 AND로 적용한다."""
    require(mode in ("bm25", "dense", "hybrid"), "검색 모드 오류")
    common = {"size": cfg["window"], "_source": cfg["source_fields"], "track_total_hits": False,
              "timeout": f'{cfg.get("search_timeout_ms", 5000)}ms'}
    filters = [*acl] + ([scope] if scope else [])
    requests, inputs = {}, {}
    if mode != "dense":
        b = {}
        if filters:
            b["filter"] = filters
        if number == 0:
            rank = {"multi_match": {"query": text, "fields": weighted_fields(cfg),
                                    "type": "best_fields", "operator": "or"}}
        if rank:
            b["must"] = [rank]
        requests[f"bm25:{number}"] = {**common, "query": {"bool": b}}
    if mode != "bm25":
        route = f"dense:{number}"
        inputs[route] = cfg["query_prefix"] + text
        knn = {"field": cfg["vector_field"], "k": cfg["window"], "num_candidates": cfg["num_candidates"],
               "query_vector": "<embedding>"}
        if filters:
            knn["filter"] = {"bool": {"filter": filters}}
        requests[route] = {**common, "knn": knn}
    return requests, inputs


def fill_vector(body, vec, dims):
    try:
        ok = (isinstance(vec, list) and len(vec) == dims and any(vec)
              and all(type(x) in (int, float) and math.isfinite(x) for x in vec))
    except OverflowError:
        ok = False
    if not ok:
        raise RuntimeError("잘못된 임베딩")
    body["knn"]["query_vector"] = vec
