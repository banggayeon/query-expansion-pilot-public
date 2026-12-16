"""검증된 어휘 절에서만 등록된 같은 개념의 다른 표기를 허용한다."""
from collections import Counter
from functools import lru_cache
from itertools import product
from math import prod
import re

from .direct_validator import MAX_NODES, MAX_WIDTH, DirectError, validate_direct
from .planner import valid_text


_QUOTED = re.compile(r"""“[^”]*”|‘[^’]*’|"[^"]*"|'[^']*'|`[^`]*`""")


def concept_index(groups):
    """한 표기가 두 개념에 걸치면 의미를 추측하지 않고 설정 오류로 처리한다."""
    if not isinstance(groups, list):
        raise ValueError("concept_groups에는 표기 목록의 배열이 필요합니다.")
    index = {}
    for number, group in enumerate(groups, 1):
        if not isinstance(group, list) or not 2 <= len(group) <= 8:
            raise ValueError(f"concept_groups {number}번 그룹은 표기 2~8개가 필요합니다.")
        for term in group:
            if not (valid_text(term, 180) and term.isprintable() and "  " not in term):
                raise ValueError(f"concept_groups {number}번 그룹의 표기를 확인하세요.")
            if term.casefold() in index:
                raise ValueError(f"concept_groups {number}번 그룹에 중복 또는 모호한 표기가 있습니다.")
            index[term.casefold()] = tuple(group)
    return index


def _leaf(node):
    """표기와 나머지 옵션을 분리한다. 구문 및 토큰 수 조건은 그대로 둔다."""
    if "match" in node:
        field, spec = next(iter(node["match"].items()))
        opts = {"query": spec} if isinstance(spec, str) else spec
    elif "multi_match" in node and node["multi_match"].get("type") != "phrase":
        field, opts = None, node["multi_match"]
    else:
        return None
    if "minimum_should_match" in opts:
        return None
    return opts["query"], field, {k: v for k, v in opts.items() if k != "query"}


def _alternative(leaf, value):
    _, field, options = leaf
    opts = dict(options, query=value, operator="and")
    return {"match": {field: opts}} if field else {"multi_match": opts}


def _either(original, alternatives):
    if not alternatives:
        return original
    return {"bool": {"should": [original, *alternatives], "minimum_should_match": 1}}


def _count(node):
    # Resolver가 만든 scope는 bool, 메타데이터 또는 텍스트 절로만 구성된다.
    if not node:
        return 0
    return 1 + sum(_count(child) for key in ("must", "should", "filter", "must_not")
                   for child in node.get("bool", {}).get(key, []))


class _TooManyVariants(Exception):
    pass


def expand_rank(cfg, query, rank, index, warnings, *, scope=None):
    """원래 계획은 보존한다. 한 목적의 확장 결과가 한도를 넘으면 통째로 원복한다."""
    if not index or not rank:
        return rank
    # 사용자가 따옴표로 지정한 문구를 약어나 동의어로 바꾸지 않는다.
    folded = _QUOTED.sub(" ", query.casefold())

    @lru_cache(maxsize=64)
    def lookup(text):
        key = text.casefold()
        group = index.get(key)
        # OC는 SOC나 EQ-OC-5의 부분 문자열로 인정하지 않는다. 뒤의 한글 조사는 허용한다.
        if group and re.search(r"(?<![\w-])" + re.escape(key) + r"(?![a-z0-9_-])", folded):
            return group
        return ()

    def leaf_variants(node, leaf):
        text, _, opts = leaf
        group = lookup(text)
        if group:
            variants = [v for v in group if v.casefold() != text.casefold()]
        elif opts.get("operator", "or").lower() == "and" and " " in text:
            # multi_match AND는 같은 필드 안에서 만족해야 한다. 필드별 제약을
            # 무너뜨리지 않도록 한 절 안에서 표기만 바꾼다.
            words = text.split()
            parts = []
            seen = set()
            i = 0
            while i < len(words):
                for end in range(len(words), i, -1):
                    span = " ".join(words[i:end])
                    registered = index.get(span.casefold())
                    if registered:
                        # '과전류 OC'를 둘 다 요구하면 별칭 하나로 두 조건을 채울 수 없다.
                        if registered in seen:
                            return node
                        seen.add(registered)
                        break
                group = lookup(span)
                parts.append([span] + [t for t in group if t.casefold() != span.casefold()])
                i = end
            if prod(map(len, parts)) > MAX_WIDTH:
                raise _TooManyVariants
            variants = [" ".join(p) for p in product(*parts)][1:]
        else:
            return node
        return _either(node, [_alternative(leaf, v) for v in variants])

    def children(nodes, *, join=False):
        # 인접한 필수 절로 나뉜 복합어도 같은 필드와 같은 옵션에서만 묶는다.
        items = nodes if isinstance(nodes, list) else [nodes]
        leaves = [_leaf(item) for item in items]
        spans = []
        i = 0
        while i < len(items):
            leaf = leaves[i]
            end = i + 1
            text = leaf[0] if leaf else ""
            if join and leaf:
                limit = end
                while limit < len(items) and leaves[limit] and leaves[limit][1:] == leaf[1:]:
                    limit += 1
                for stop in range(limit, end, -1):
                    candidate = " ".join(x[0] for x in leaves[i:stop])
                    if candidate.casefold() in index:
                        text, end = candidate, stop
                        break
            spans.append((i, end, text, index.get(text.casefold())))
            i = end

        # 모델이 이미 두 표기를 쓴 경우에는 입력에 한 표기만 있어도 중복을 막는다.
        counts = Counter(group for _, _, _, group in spans)
        result = []
        for start, end, text, group in spans:
            if group and (counts[group] > 1 or not lookup(text)):
                result.extend(items[start:end])
            elif end == start + 1:
                result.append(visit(items[start]))
            else:
                original = {"bool": {"must": items[start:end]}}
                result.append(_either(original, [_alternative(leaves[start], v) for v in group
                                                 if v.casefold() != text.casefold()]))
        return result if isinstance(nodes, list) else result[0]

    def visit(node):
        leaf = _leaf(node)
        if leaf:
            return leaf_variants(node, leaf)
        if "dis_max" in node:
            opts = node["dis_max"]
            return {"dis_max": dict(opts, queries=children(opts["queries"]))}
        if "bool" not in node:
            return node
        b = dict(node["bool"])
        if "must" in b:
            b["must"] = children(b["must"], join=True)
        minimum = b.get("minimum_should_match", 0 if "must" in b or "filter" in b else 1)
        if "should" in b and minimum == 1:
            b["should"] = children(b["should"])
        return {"bool": b}

    try:
        expanded = visit(rank)
        if expanded == rank:
            return rank
        if scope and _count(scope) + _count(expanded) > MAX_NODES:
            raise _TooManyVariants
        validate_direct(cfg, query, {"query": expanded})
    except (DirectError, _TooManyVariants) as err:
        warnings.append({"code": "concept_expansion_skipped",
                         "reason": getattr(err, "code", "complexity")})
        return rank
    return expanded
