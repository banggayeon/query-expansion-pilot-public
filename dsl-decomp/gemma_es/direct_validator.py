"""모델이 생성한 ES query를 검사한다. 재작성, 자동 완화, 네트워크 I/O 없음."""
from datetime import datetime
import json
import re

from .planner import PlanError, check_query, grounded, valid_text

BOOL = ("must", "filter", "should", "must_not")
MAX_DEPTH, MAX_NODES, MAX_WIDTH = 5, 32, 12
MAX_WORK = 768
_PERCENT = re.compile(r"(?:100|[1-9]?[0-9])%")
_INSTANT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
                      r"(?:\.[0-9]{1,3})?(?:Z|[+-](?:(?:0[0-9]|1[0-7]):[0-5][0-9]|18:00))")
_WEIGHT = re.compile(r"[0-9](?:\.[0-9]{1,4})?")


class DirectError(PlanError):
    """진단 로그에는 모델이 지정한 키, 값, 문서, 원문을 넣지 않는다."""
    def __init__(self, code, path):
        self.code = code
        super().__init__(f"direct/{code} ({path})")


def _ok(test, code, path):
    if not test:
        raise DirectError(code, path)


def _number(x, low, high):
    # bool, NaN, 무한대, 과도하게 큰 int도 거부한다.
    return type(x) in (int, float) and low <= x <= high


def _options(obj, allowed, path):
    _ok(isinstance(obj, dict) and set(obj) <= allowed, "options", path)
    _ok(_number(obj.get("boost", 1), 0.1, 5), "boost", path)
    _ok(_number(obj.get("tie_breaker", 0), 0, 1), "tie_breaker", path)


def _minimum(value, count, path, lower=0):
    if isinstance(value, str) and _PERCENT.fullmatch(value):
        number = count * int(value[:-1]) // 100
        _ok(number >= lower, "minimum", path)
    else:
        _ok(type(value) is int and lower <= value <= count, "minimum", path)


def _date(value, path):
    _ok(valid_text(value, 40) and _INSTANT.fullmatch(value), "date_format", path)
    try:
        # Python 3.10은 소수점 이하 3자리 또는 6자리만 읽는다.
        value = re.sub(r"\.([0-9]{1,3})", lambda m: "." + m[1].ljust(3, "0"), value)
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise DirectError("date_value", path) from None


def _one(obj, path):
    _ok(isinstance(obj, dict) and len(obj) == 1, "one_key", path)
    return next(iter(obj.items()))


class _Validator:
    def __init__(self, cfg, original):
        self.original = original
        self.text_fields = set(cfg["text_fields"])
        self.meta = {v["path"]: v for v in cfg["fields"].values() if v["prefilter"]}
        self.nodes = self.work = 0
        self.warnings = []

    def warn(self, code, path):
        self.warnings.append({"code": code, "path": path})

    def charge(self, units, path):
        # 정적 추정치다. 분석기 토큰 확장 및 실제 Lucene 실행 시간을 예측하지 않는다.
        self.work += units
        _ok(self.work <= MAX_WORK, "work_limit", path)

    def visit(self, obj, path="query", depth=0, negative=False):
        self.nodes += 1
        _ok(depth <= MAX_DEPTH and self.nodes <= MAX_NODES, "complexity", path)
        op, spec = _one(obj, path)
        _ok(isinstance(spec, dict) and spec, "object", path)
        if op == "bool":
            _options(spec, {*BOOL, "minimum_should_match", "boost"}, path)
            sizes = {}
            for key in BOOL:
                if key not in spec:
                    continue
                children = spec[key] if isinstance(spec[key], list) else [spec[key]]
                _ok(1 <= len(children) <= MAX_WIDTH, "width", path)
                sizes[key] = len(children)
                for i, child in enumerate(children):
                    self.visit(child, f"{path}.bool.{key}[{i}]", depth+1, negative ^ (key == "must_not"))
            _ok(sizes.keys() - {"must_not"}, "no_positive_clause", path)
            mixed = "must" in sizes or "filter" in sizes
            if "minimum_should_match" in spec:
                _ok("should" in sizes, "minimum", path)
                _minimum(spec["minimum_should_match"], sizes["should"], path, 0 if mixed else 1)
            elif "should" in sizes and mixed:
                # ES의 유효한 암시값 0을 보존하되 의도와 맞는지 진단에 남긴다.
                self.warn("implicit_optional_should", path)
        elif op == "dis_max":
            _options(spec, {"queries", "tie_breaker", "boost"}, path)
            items = spec.get("queries")
            _ok(isinstance(items, list) and 1 <= len(items) <= MAX_WIDTH, "width", path)
            for i, child in enumerate(items):
                self.visit(child, f"{path}.dis_max.queries[{i}]", depth+1, negative)
        elif op == "constant_score":
            _options(spec, {"filter", "boost"}, path)
            self.visit(spec.get("filter"), path+".constant_score.filter", depth+1, negative)
        elif op in ("match", "match_phrase", "multi_match"):
            self.text(op, spec, path, negative)
        elif op in ("term", "terms", "range", "exists"):
            self.structured(op, spec, path)
        else:
            raise DirectError("operator", path)

    def text(self, op, obj, path, negative):
        multi = op == "multi_match"
        allowed = {"query", "boost"}
        if multi:
            kind = obj.get("type", "best_fields")
            _ok(kind in ("best_fields", "most_fields", "phrase"), "multi_type", path)
            phrase = kind == "phrase"
            allowed.update(("fields", "type", "tie_breaker"))
            fields = obj.get("fields")
            _ok(isinstance(fields, list) and 1 <= len(fields) <= 16, "explicit_fields", path)
            names = set()
            for f in fields:
                _ok(valid_text(f, 256), "text_field", path)
                field, sep, boost = f.partition("^")
                _ok(field in self.text_fields and field not in names, "text_field", path)
                if sep:
                    _ok(_WEIGHT.fullmatch(boost) and 0.1 <= float(boost) <= 5, "field_boost", path)
                names.add(field)
            count = len(names)
        else:
            field, obj = _one(obj, path)
            _ok(field in self.text_fields, "text_field", path)
            if isinstance(obj, str):
                obj = {"query": obj}  # 검사용 지역 변수. 원본은 변경하지 않는다.
            phrase, count = op == "match_phrase", 1
        allowed.update({"slop"} if phrase else {"operator", "minimum_should_match"})
        _options(obj, allowed, path)
        value = obj.get("query")
        _ok(valid_text(value, 180) and all(c.isprintable() for c in value), "text_value", path)
        slop = obj.get("slop", 0)
        _ok(type(slop) is int and 0 <= slop <= 10, "slop", path)
        operator = obj.get("operator", "or")
        _ok(operator in ("and","or","AND","OR"), "operator_value", path)
        if "minimum_should_match" in obj:
            _minimum(obj["minimum_should_match"], 64, path)
        if negative and not phrase:
            self.warn("must_not_match", path)
        if multi and count > 1 and operator.lower() == "and" and len(value.split()) > 1:
            self.warn("same_field_and", path)
        self.charge(count * max(len(value.split()), (len(value)+7)//8) * (1+slop), path)

    def structured(self, op, obj, path):
        if op == "exists":
            _options(obj, {"field", "boost"}, path)
            field = obj.get("field")
            _ok(isinstance(field, str) and (field in self.text_fields or field in self.meta),
                "exists_field", path)
            self.charge(1, path)
            return
        if op == "terms" and "boost" in obj:
            _ok(_number(obj["boost"], 0.1, 5), "boost", path)
            obj = {k: v for k, v in obj.items() if k != "boost"}
        field, value = _one(obj, path)
        spec = self.meta.get(field)
        _ok(spec and spec["type"] == ("date" if op == "range" else "keyword"), "field_type", path)
        if op == "range":
            _options(value, {"gt","gte","lt","lte","format","boost"}, path)
            _ok(value.get("format", "strict_date_optional_time") == "strict_date_optional_time",
                "date_format", path)
            lower = set(value) & {"gt", "gte"}
            upper = set(value) & {"lt", "lte"}
            _ok((lower or upper) and len(lower) <= 1 and len(upper) <= 1, "date_bounds", path)
            bounds = {k:_date(value[k], path) for k in lower | upper}
            if lower and upper:
                a, b = bounds[next(iter(lower))], bounds[next(iter(upper))]
                _ok(a < b or (a == b and "gte" in value and "lte" in value), "date_order", path)
            self.charge(1, path)
            return
        if op == "term":
            if isinstance(value, dict):
                _options(value, {"value", "boost"}, path)
                value = value.get("value")
            value = [value]
        _ok(isinstance(value, list) and 1 <= len(value) <= 12, "term_count", path)
        for v in value:
            _ok(valid_text(v, 140) and grounded(v, self.original, self.original, "keyword")
                and ("pattern" not in spec or re.fullmatch(spec["pattern"], v)), "term_value", path)
        self.charge(len(value), path)


def validate_direct(cfg, query, document):
    """허용된 단일 {"query": ...} 객체를 검사하고 경고를 반환한다."""
    check_query(query)
    _ok(isinstance(document, dict) and set(document) == {"query"}, "query_only", "root")
    v = _Validator(cfg, query)
    v.visit(document["query"])
    try:
        size = len(json.dumps(document, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    except (ValueError, TypeError, RecursionError):
        raise DirectError("json", "root") from None
    _ok(size <= 32000, "size", "root")
    return v.warnings
