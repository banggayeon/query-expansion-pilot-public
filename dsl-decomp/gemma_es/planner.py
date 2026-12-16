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


def valid_text(v, limit=500):
    return (isinstance(v, str) and 0 < len(v) <= limit and v.strip() == v
            and all(not (0xD800 <= ord(c) <= 0xDFFF) for c in v))


def check_query(query):
    require(valid_text(query, 4000), "검색 질문은 앞뒤 공백 없는 1~4000자여야 합니다.")


def messages(cfg, query, ref):
    check_query(query)
    fields = {key: {k: spec[k] for k in ("type", "description", "pattern") if k in spec}
              for key, spec in cfg["fields"].items() if spec["prefilter"]}
    payload = {"query": query, "today_kst": ref.isoformat(), "fields": fields,
               "text_fields": list(cfg["text_fields"]), "max_goals": cfg.get("max_goals", 3)}
    return PROMPT.read_text(encoding="utf-8").strip(), json.dumps(payload, ensure_ascii=False)


def _unique(items):
    result = {}
    for k, v in items:
        require(k not in result, "중복 JSON 키입니다.")
        result[k] = v
    return result


def _reject_constant(_):
    raise PlanError("비표준 JSON 상수입니다.")


def parse_response(text):
    require(isinstance(text, str) and len(text) <= 32000, "모델 응답 크기 또는 형식 오류")
    raw = text.strip()
    block = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, flags=re.I | re.S)
    try:
        return json.loads(block[1] if block else raw, object_pairs_hook=_unique,
                          parse_constant=_reject_constant)
    except PlanError:
        raise
    except (ValueError, RecursionError):
        raise PlanError("모델 응답에 JSON 객체 하나가 필요합니다.") from None


def grounded(value, query, span, field_type):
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
