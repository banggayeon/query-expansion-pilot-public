"""검증된 계획을 ES 8.15 검색 요청으로 변환한다. 네트워크 호출 없음."""
import math
from copy import deepcopy

from .config import validate_filters
from .planner import check_query, date_bounds, validate_plan


def access_filters(cfg, user_filters=None):
    """user_filters는 인증된 서버 코드가 만든다. 사용자 입력이나 LLM 출력은 금지한다."""
    filters = [] if user_filters is None else user_filters
    validate_filters(filters)
    if cfg["require_user_filters"] and not filters:
        raise PermissionError("사용자 권한 필터가 없어 검색을 중단합니다.")
    return deepcopy(cfg["base_filters"] + filters)


def _meta(cfg, atom, ref):
    spec = cfg["fields"].get(atom["field"])
    if not spec or not spec["prefilter"]:
        return None
    path = spec["path"]
    if spec["type"] == "keyword":
        return {"term": {path: atom["value"]}}
    bounds = date_bounds(atom["op"], atom["value"], ref)
    return {"range": {path: {**bounds, "format": "strict_date_optional_time"}}}


def _join(op, clauses, *, scoring=False):
    if len(clauses) == 1:
        return clauses[0]
    if op == "any":
        return {"bool": {"should": clauses, "minimum_should_match": 1}}
    return {"bool": {"must" if scoring else "filter": clauses}}


def _project(node, leaves, *, sufficient=False):
    """기본은 검색 범위를 제한할 필요조건, sufficient는 본문 없이도 성립하는 대안.

    미지원 원자는 필요조건 계산에서 참, 충분조건 계산에서 거짓으로 다룬다.
    부정 내부가 불완전하면 두 경우 모두 해당 부분식을 통째로 미지원으로 본다.
    """
    if isinstance(node, str):
        q = leaves[node]
        return (q, True, {node}) if q is not None else (None, False, set())
    op, children = next(iter(node.items()))
    if op == "not":
        q, exact, used = _project(children, leaves)
        if not exact:  # 부분적으로 표현한 A를 부정하면 진짜 후보를 버릴 수 있다.
            return None, False, set()
        return {"bool": {"must_not": [q]}}, True, used
    parts = [_project(c, leaves, sufficient=sufficient) for c in children]
    clauses = [q for q, _, _ in parts if q is not None]
    needs_all = op == ("all" if sufficient else "any")
    if not clauses or (needs_all and len(clauses) < len(parts)):
        return None, False, set()
    return (_join(op, clauses), all(p[1] for p in parts), set().union(*(p[2] for p in parts)))


def _match(cfg, text, phrase=False):
    fields = [f"{path}^{weight}" for path, weight in cfg["text_fields"].items()]
    opts = {"query": text, "fields": fields}
    if phrase:
        opts.update(type="phrase", slop=0, boost=1.6)
    else:
        opts.update(type="best_fields", operator="or")
    return {"multi_match": opts}


def _bonus(node, atoms, leaves, cfg, terms):
    """원문 조건의 묶음이 함께 발견될 때의 추가 점수. 결코 필수 조건으로 쓰지 않는다."""
    if isinstance(node, str):
        atom = atoms[node]
        if atom["field"] == "_text":
            # 긴 판정 명제의 부정 대상이나 서술어를 검색어로 가산하지 않는다.
            value = atom["value"]
            if value in atom["span"] and any(value in t for t in terms):
                return _match(cfg, value)
            return None
        return leaves[node]
    op, children = next(iter(node.items()))
    if op == "not":
        return None
    clauses = [_bonus(c, atoms, leaves, cfg, terms) for c in children]
    # 미지원 명제를 빼고 설비 ID 자체에만 점수를 주지 않도록 한다.
    return _join(op, clauses, scoring=True) if all(clauses) else None


def compile_plan(cfg, query, plan, ref, *, user_filters=None, mode="hybrid"):
    """plan=None은 명시적으로 원문 검색을 요청했을 때만 쓴다."""
    if mode not in ("bm25", "dense", "hybrid"):
        raise ValueError("mode는 bm25, dense 또는 hybrid여야 합니다.")
    check_query(query)
    filters = access_filters(cfg, user_filters)
    used, atoms, bonus, warnings = set(), {}, None, []
    metadata_alternative = None
    terms, semantic = [query], [query]
    if plan is not None:
        validate_plan(plan, cfg, query, ref)
        atoms = {a["id"]: a for a in plan["atoms"]}
        leaves = {k: _meta(cfg, a, ref) for k, a in atoms.items()}
        terms = list(dict.fromkeys(plan["keywords"]))
        if plan["unresolved"]:
            warnings.append("해석이 모호해 모델이 제안한 필터를 보류했습니다.")
        else:
            q, _, used = _project(plan["where"], leaves)
            if q is not None:
                filters.append(q)
            metadata_alternative, _, _ = _project(plan["where"], leaves, sufficient=True)
            if any(a["field"] == "_text" for a in atoms.values()):
                bonus = _bonus(plan["where"], atoms, leaves, cfg, terms)
        if not terms and len(used) != len(atoms):
            terms = [query]
        rewrite = plan["semantic"]
        if cfg["use_rewrite"] and rewrite and rewrite != query:
            semantic.append(rewrite)
    bodies = {}
    common = {"size": cfg["window"], "_source": cfg["source_fields"], "track_total_hits": False}
    if mode != "dense":
        b = {}
        if filters:
            b["filter"] = filters
        if terms:
            # 여러 키워드를 한 BM25 요청에 묶는다. 구문 일치는 가산점만 준다.
            recalls = [_match(cfg, t) for t in terms]
            if metadata_alternative is not None:
                # 'EQ-17 기록 또는 누수'는 누수라는 단어가 없는 EQ-17도 후보가 된다.
                recalls.append({"constant_score": {"filter": metadata_alternative}})
            b["must"] = [_join("any", recalls, scoring=True)]
            b["should"] = [_match(cfg, t, phrase=True) for t in terms]
            if bonus is not None:
                b["should"].append(bonus)
            b["minimum_should_match"] = 0
        bodies["bm25:0"] = {**common, "query": {"bool": b}}
    inputs = {}
    if mode != "bm25":
        for i, text in enumerate(semantic):
            route = f"dense:{i}"
            inputs[route] = cfg["query_prefix"] + text
            knn = {"field": cfg["vector_field"], "k": cfg["window"],
                   "num_candidates": cfg["num_candidates"], "query_vector": "<embedding>"}
            if filters:
                knn["filter"] = {"bool": {"filter": filters}}
            bodies[route] = {**common, "knn": knn}
    return {"requests": bodies, "embedding_inputs": inputs,
            "filter_atom_ids": sorted(used), "deferred_atom_ids": sorted(set(atoms) - used),
            "warnings": warnings}


def fill_vector(body, vector, dims):
    try:
        valid = (isinstance(vector, list) and len(vector) == dims and any(vector)
                 and all(type(x) in (int, float) and math.isfinite(x) for x in vector))
    except OverflowError:
        valid = False
    if not valid:
        raise RuntimeError("임베딩 차원, 유한성 또는 영벡터 오류")
    body["knn"]["query_vector"] = vector
