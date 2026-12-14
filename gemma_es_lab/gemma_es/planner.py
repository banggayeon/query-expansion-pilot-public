"""한 번의 Gemma 응답을 제한된 검색 계획으로 검증한다."""
import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

PROMPT = Path(__file__).with_name("prompts") / "gemma4_prompt_ko.txt"
KST = timezone(timedelta(hours=9))
DATE_OPS = {"on", "from", "through", "before", "after"}


class PlanError(ValueError):
    pass


def require(test, message):
    if not test:
        raise PlanError(message)


def today():
    return datetime.now(KST).date()


def period(value: str, ref: date):
    """KST 달력 기준 [시작, 다음 기간 시작). 월말·윤년을 계산한다."""
    v = re.sub(r"\s+", "", value)
    if v in ("오늘", "어제"):
        start = ref - timedelta(days=int(v == "어제"))
        return start, start + timedelta(days=1)
    if v in ("이번달", "지난달"):
        first = ref.replace(day=1)
        d = first if v == "이번달" else first - timedelta(days=1)
        y, m, day = d.year, d.month, None
    elif v in ("올해", "작년"):
        y, m, day = ref.year - int(v == "작년"), None, None
    else:
        match = re.fullmatch(r"([0-9]{4})년(?:([0-9]{1,2})월(?:([0-9]{1,2})일)?)?", v)
        match = match or re.fullmatch(r"([0-9]{4})-([0-9]{2})(?:-([0-9]{2}))?", v)
        require(match, "지원하지 않는 날짜 형식입니다.")
        y, m, day = (int(p) if p is not None else None for p in match.groups())
    if m is None:
        return date(y, 1, 1), date(y + 1, 1, 1)
    if day is None:
        return date(y, m, 1), date(y + m // 12, m % 12 + 1, 1)
    start = date(y, m, day)
    return start, start + timedelta(days=1)


def date_bounds(op, value, ref):
    try:
        start, end = period(value, ref)
    except (ValueError, OverflowError):
        raise PlanError("유효하지 않거나 지원하지 않는 날짜입니다.") from None
    a, b = [d.isoformat() + "T00:00:00+09:00" for d in (start, end)]
    return {"on": {"gte": a, "lt": b}, "from": {"gte": a}, "through": {"lt": b},
            "before": {"lt": a}, "after": {"gte": b}}[op]


def _string(v, limit=500):
    return (isinstance(v, str) and 0 < len(v) <= limit and v.strip() == v
            and all(not (0xD800 <= ord(c) <= 0xDFFF) for c in v))


def check_query(query):
    require(_string(query, 4000), "검색 질문은 앞뒤 공백 없는 1~4000자여야 합니다.")


def messages(cfg, query, ref):
    check_query(query)
    # 인증, 실제 ES 필드 경로, 접근 권한 등은 모델 입력에서 제외한다.
    fields = {name: {k: spec[k] for k in ("description", "type", "pattern") if k in spec}
              for name, spec in cfg["fields"].items()}
    payload = {"query": query, "today_kst": ref.isoformat(), "fields": fields}
    return PROMPT.read_text(encoding="utf-8").strip(), json.dumps(payload, ensure_ascii=False)


def _unique(items):
    result = {}
    for k, v in items:
        require(k not in result, "중복 JSON 키입니다.")
        result[k] = v
    return result


def parse_response(text):
    require(isinstance(text, str) and len(text) <= 32000, "모델 응답 크기 또는 형식 오류")
    raw = text.strip()
    block = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, flags=re.I | re.S)
    try:
        return json.loads(block[1] if block else raw, object_pairs_hook=_unique)
    except PlanError:
        raise
    except (ValueError, RecursionError):
        raise PlanError("모델 응답에 JSON 객체 하나가 필요합니다.") from None


def _grounded(value, query, span, field_type):
    # EQ-17에서 EQ-1만 뽑거나, 2026년 11월에서 연도만 가져오는 경우를 막는다.
    if value not in span:
        return False
    left, right = "", ""
    if field_type == "keyword" and value.isascii():
        left, right = r"(?<![a-zA-Z0-9_-])", r"(?![a-zA-Z0-9_-])"
    elif field_type == "date":
        left, right = r"(?<![0-9])", r"(?![0-9]|-[0-9])"
        if value.endswith("년"):
            right += r"(?!\s*[0-9]{1,2}\s*월)"
        if value.endswith("월"):
            right += r"(?!\s*[0-9]{1,2}\s*일)"
    expr = re.compile(left + re.escape(value) + right)
    return any(expr.match(query, index + fragment.start())
               for index in (part.start() for part in re.finditer(re.escape(span), query))
               for fragment in re.finditer(re.escape(value), span))


def validate_plan(plan, cfg, query, ref):
    check_query(query)
    keys = {"atoms", "where", "keywords", "semantic", "unresolved"}
    require(isinstance(plan, dict) and set(plan) == keys, "계획 최상위 키 5개를 확인하세요.")
    require(isinstance(plan["atoms"], list) and 1 <= len(plan["atoms"]) <= 20, "atoms 개수 오류")
    ids = set()
    for atom in plan["atoms"]:
        require(isinstance(atom, dict) and set(atom) == {"id", "span", "field", "op", "value"}
                and all(_string(x) for x in atom.values()), "원자 구조 또는 문자열 오류")
        aid, span, field, op, val = (atom[k] for k in ("id", "span", "field", "op", "value"))
        require(re.fullmatch(r"c[1-9][0-9]?", aid) and aid not in ids, "원자 ID 중복 또는 형식 오류")
        ids.add(aid)
        require(span in query, f"{aid}의 span이 원문에 없습니다.")
        if field == "_text":
            require(op == "verify", f"{aid}의 본문 연산이 잘못되었습니다.")
            continue
        spec = cfg["fields"].get(field)
        require(spec, f"{aid}에 허용되지 않은 필드가 있습니다.")
        require(_grounded(val, query, span, spec["type"]), f"{aid} 값의 원문 근거가 불충분합니다.")
        if spec["type"] == "keyword":
            require(op == "eq" and ("pattern" not in spec or re.fullmatch(spec["pattern"], val)),
                    f"{aid}의 식별자 형식 또는 연산 오류")
        else:
            require(op in DATE_OPS, f"{aid}의 날짜 연산 오류")
            date_bounds(op, val, ref)
    refs = set()
    count = 0

    def visit(node, depth=0):
        nonlocal count
        count += 1
        require(depth <= 8 and count <= 80, "조건식 깊이 또는 크기 초과")
        if isinstance(node, str):
            require(node in ids, "where에 없는 원자 ID를 참조했습니다.")
            refs.add(node)
            return
        require(isinstance(node, dict) and len(node) == 1, "where 조건식 구조 오류")
        op, children = next(iter(node.items()))
        if op == "not":
            visit(children, depth + 1)
        else:
            require(op in ("all", "any") and isinstance(children, list) and 2 <= len(children) <= 20,
                    "all 또는 any에는 두 개 이상의 조건이 필요합니다.")
            for child in children:
                visit(child, depth + 1)

    visit(plan["where"])
    require(refs == ids, "where에서 누락된 원자가 있습니다.")
    for key, limit, width in (("keywords", 3, 150), ("unresolved", 10, 500)):
        values = plan[key]
        require(isinstance(values, list) and len(values) <= limit
                and all(_string(v, width) for v in values), f"{key} 형식 오류")
    require(plan["semantic"] == "" or _string(plan["semantic"], 1500), "semantic 형식 오류")
    return plan
