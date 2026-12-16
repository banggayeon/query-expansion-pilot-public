"""합성 문서용 로컬 검사기. 실제 Elasticsearch의 분석기·점수·ANN은 재현하지 않는다.

단어 경계로 토큰을 나누고 구문은 순방향 간격만 본다. 어휘 점수는 단어 빈도
포화식과 필드 가중치, 벡터 점수는 전수 코사인 비교로 계산한다.
"""
from datetime import datetime, timezone
import math
import re


def _tokens(text):
    return re.findall(r"\w+", text.casefold())


def _phrase(words, terms, slop):
    for start, word in enumerate(words):
        if word != terms[0]:
            continue
        pos = start
        try:
            for term in terms[1:]:
                pos = words.index(term, pos + 1)
        except ValueError:
            continue
        if pos - start + 1 - len(terms) <= slop:
            return True
    return False


def _minimum(value, total):
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]+%?", value):
        if not value.endswith("%"):
            return int(value)
        percent = int(value[:-1])
        if percent <= 100:
            return total * percent // 100
    raise ValueError("합성 검사기의 minimum_should_match는 음이 아닌 정수 또는 0~100%입니다.")


def _best(scores, tie_breaker):
    if not scores:
        return None
    best = max(scores)
    return best + tie_breaker * (sum(scores) - best)


def _lexical(doc, fields, opts, phrase):
    terms = _tokens(opts["query"])
    required = max(1, _minimum(opts.get("minimum_should_match", 0), len(terms)))
    if opts.get("operator", "or").lower() == "and":
        required = max(required, len(terms))
    scores = []
    for field in fields:
        path, _, weight = field.partition("^")
        words = _tokens(doc.get(path) or "")
        counts = [words.count(term) for term in terms]
        if sum(n > 0 for n in counts) < required:
            continue
        if phrase and not _phrase(words, terms, opts.get("slop", 0)):
            continue
        score = sum(2.2 * n / (1.2 + n) for n in counts)
        scores.append(score * float(weight or 1) * opts.get("boost", 1))
    default_tie = 1 if opts.get("type") == "most_fields" else 0
    return _best(scores, opts.get("tie_breaker", default_tie))


def _clauses(obj):
    return obj if isinstance(obj, list) else [obj]


def _date(text, end_of_day=False):
    stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if end_of_day and len(text) == 10:
        stamp = stamp.replace(hour=23, minute=59, second=59, microsecond=999999)
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)


def _score(doc, query):
    """None은 불일치, 0은 점수를 더하지 않는 일치다."""
    (kind, spec), = query.items()
    if kind == "bool":
        if any(_score(doc, q) is None for q in _clauses(spec.get("filter", []))):
            return None
        if any(_score(doc, q) is not None for q in _clauses(spec.get("must_not", []))):
            return None
        must = [_score(doc, q) for q in _clauses(spec.get("must", []))]
        if None in must:
            return None
        options = _clauses(spec.get("should", []))
        hits = [s for q in options if (s := _score(doc, q)) is not None]
        required = _minimum(spec.get("minimum_should_match", 0), len(options))
        if options and not must and not spec.get("filter"):
            required = max(1, required)
        if len(hits) < required:
            return None
        return (sum(must) + sum(hits)) * spec.get("boost", 1)
    if kind == "constant_score":
        return spec.get("boost", 1.0) if _score(doc, spec["filter"]) is not None else None
    if kind == "dis_max":
        scores = [s for q in spec["queries"] if (s := _score(doc, q)) is not None]
        best = _best(scores, spec.get("tie_breaker", 0))
        return best * spec.get("boost", 1) if best is not None else None
    if kind == "multi_match":
        if spec.get("type", "best_fields") not in ("best_fields", "most_fields", "phrase"):
            raise ValueError("지원하지 않는 multi_match 유형")
        return _lexical(doc, spec["fields"], spec, spec.get("type") == "phrase")
    if kind == "match_all":
        return spec.get("boost", 1.0)
    if kind == "exists":
        present = any(v is not None for v in _clauses(doc.get(spec["field"])))
        return spec.get("boost", 1.0) if present else None
    if kind == "terms":
        (field, values), = ((k, v) for k, v in spec.items() if k != "boost")
        if not isinstance(values, list):
            raise ValueError("합성 검사기의 terms는 값 목록만 지원합니다.")
        found = any(v in values for v in _clauses(doc.get(field)))
        return spec.get("boost", 1.0) if found else None
    (field, value), = spec.items()
    if kind in ("match", "match_phrase"):
        opts = value if isinstance(value, dict) else {"query": value}
        return _lexical(doc, [field], opts, kind == "match_phrase")
    if kind == "term":
        opts = value if isinstance(value, dict) else {"value": value}
        return opts.get("boost", 1.0) if opts["value"] in _clauses(doc.get(field)) else None
    if kind == "range":
        if doc.get(field) is None:
            return None
        stamp = _date(doc[field])
        if set(value) - {"gt", "gte", "lt", "lte", "format", "boost"}:
            raise ValueError("지원하지 않는 날짜 범위 연산")
        if "gt" in value and stamp <= _date(value["gt"], end_of_day=True):
            return None
        if "gte" in value and stamp < _date(value["gte"]):
            return None
        if "lt" in value and stamp >= _date(value["lt"]):
            return None
        if "lte" in value and stamp > _date(value["lte"], end_of_day=True):
            return None
        return value.get("boost", 1.0)
    raise ValueError(f"합성 검사기가 지원하지 않는 절 {kind}")


def _knn(doc, spec):
    if any(_score(doc, q) is None for q in _clauses(spec.get("filter", []))):
        return None
    if spec["field"] not in doc:
        return None
    a, b = doc[spec["field"]], spec["query_vector"]
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return (1 + dot / (math.hypot(*a) * math.hypot(*b))) / 2


class MiniIndex:
    def __init__(self, docs):
        self.docs = docs

    def search(self, body):
        if ("query" in body) == ("knn" in body):
            raise ValueError("query와 knn 중 하나가 필요합니다.")
        fields = body.get("_source")
        limit = body.get("size", 10)
        if "knn" in body:
            limit = min(limit, body["knn"]["k"], body["knn"]["num_candidates"])
        hits = []
        for doc in self.docs:
            score = _knn(doc, body["knn"]) if "knn" in body else _score(doc, body["query"])
            if score is not None:
                source = {k: v for k, v in doc.items() if k != "_id"
                          and (fields is None or k in fields)}
                hits.append({"_index": "demo", "_id": doc["_id"], "_score": score,
                             "_source": source})
        hits.sort(key=lambda hit: (-hit["_score"], hit["_id"]))
        return {"timed_out": False, "_shards": {"total": 1, "successful": 1, "failed": 0},
                "hits": {"hits": hits[:limit]}}
