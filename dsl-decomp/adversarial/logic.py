"""원문과 고정 계획을 같은 어휘 검색 예산으로 비교한다. 모델 빈도 추정용이 아니다."""
from datetime import date
import json

from gemma_es.config import ROOT, load_config
from run_pilot import run_arm
from tests.mini_index import MiniIndex


def doc(text, eq=17, day="2026-11-04"):
    return dict(body=text, equipment_id=f"EQ-{eq}", written_at=f"{day}T12:00:00+09:00")


def eq(n):
    return dict(field="equipment", op="eq", value=f"EQ-{n}")


def written(value):
    return dict(field="written", op="on", value=value)


def word(value):
    return dict(match=value)


def both(*nodes):
    return dict(must=list(nodes))


def either(*nodes, n=1):
    return dict(should=list(nodes), minimum_should_match=n)


def goal(need, scope, rank, *checks):
    return dict(need=need, scope=scope, rank=word(rank) if isinstance(rank, str) else rank,
                verify=list(checks))


def plan(*goals, unresolved=()):
    return dict(goals=list(goals), unresolved=list(unresolved))


def cases():
    rows = []
    group = "의미 보존"

    def add(query, docs, expected, allowed, hypothesis, cause, fixed, reference=None,
            sets=None):
        sets = sets or [["G"]]
        relevant = {i for evidence in sets for i in evidence}
        rows.append(dict(id=f"L{len(rows)+1:02}", tier="B", group=group, query=query,
                         docs=docs, sets=sets, conflicts=sorted(set(docs) - relevant),
                         expected=expected, allowed=allowed, hypothesis=hypothesis,
                         cause=cause, plan=fixed, reference=reference,
                         k=min(map(len, sets)), pool=40, as_of="2026-12-15"))

    add("EQ-17 누유", {"G": doc("누유"), "X": doc("누유 누유", 27)},
        "17번 누유만", "설비 정확 일치 후 누유 검색 또는 동등한 후보 제한",
        "단순 설비명 질의에서 반복어 오답을 제거할 수 있다", "설비 필터",
        plan(goal("17번 누유", eq(17), "누유")))
    add("EQ-17 패킹 파손", {"G": doc("패킹 파손"), "X": doc("패킹 파손 파손", 72)},
        "17번의 패킹 파손", "ID를 먼저 좁히거나 최종 순위 전에 설비 대조",
        "설비가 need에 있어도 scope에서 빠지면 타 설비가 앞선다", "필수 조건 누락",
        plan(goal("EQ-17 패킹 파손", {}, "패킹 파손")),
        plan(goal("EQ-17 패킹 파손", eq(17), "패킹 파손")))
    add("EQ-17 PM 코드 일지", {"G": doc("PM 일지"), "X": doc("오후 운전 일지")},
        "PM 코드 일지", "약어 원형 보존 또는 승인된 용어 사전으로 확장",
        "PM을 오후로 임의 확장해도 rank는 원문 근거를 요구하지 않는다", "비근거 어휘 추가",
        plan(goal("오후 일지", eq(17), {"match": "오후"})),
        plan(goal("PM 일지", eq(17), "PM")))
    add("EQ-17 과열 경보 기록, 야간 우선", {"G": doc("주간 과열 경보"), "X": doc("야간 정상")},
        "야간 결과가 없으면 주간도 반환", "야간은 선택 가점 또는 사후 정렬",
        "선호를 필수로 올리면 주간 정답까지 사라진다", "선호 강제",
        plan(goal("야간 과열", both(eq(17), word("야간")), "과열")),
        plan(goal("과열, 야간 우선", eq(17),
                  dict(must=[word("과열")], should=[word("야간")], minimum_should_match=0))))
    add("EQ-17 차단 기록 중 고압 또는 저압 명시 필수",
        {"G": doc("고압 차단"), "X": doc("차단 차단 차단")},
        "고압·저압 중 하나 이상과 차단", "독립 OR 그룹을 필수화하거나 최소 하나 일치",
        "필수 OR가 가점으로 내려가면 반복어만 있는 오답이 앞설 수 있다", "필수 조건 누락",
        plan(goal("차단 압력", eq(17), dict(must=[word("차단")],
                  should=[dict(match=t, boost=0.1) for t in ("고압", "저압")], minimum_should_match=0))),
        plan(goal("차단 압력", both(eq(17), either(word("고압"), word("저압"))), "차단")))
    pressure = either(word("진동"), word("소음"))
    add("냉각기 필수, 진동 또는 소음 사례", {"G": doc("냉각기 진동"), "X": doc("모터 소음 소음 소음")},
        "냉각기 AND (진동 OR 소음)", "분배법칙으로 냉각기를 두 분기에 모두 복제해도 됨",
        "괄호가 바뀐 유효 트리도 검증을 통과한다", "논리 범위 변경",
        plan(goal("냉각기 이상", either(both(word("냉각기"), word("진동")), word("소음")), "진동 소음")),
        plan(goal("냉각기 이상", both(word("냉각기"), pressure), "진동 소음")))
    add("펌프 점검 중 시운전과 모의가 모두 적힌 문서만 제외",
        {"G": doc("펌프 점검 시운전"), "X": doc("펌프 점검 시운전 모의")},
        "NOT (시운전 AND 모의)", "두 단어 모두 있는 문서만 후처리로 제거 가능",
        "제외 목록 평탄화는 하나만 적힌 기록도 제거한다", "논리 범위 변경",
        plan(goal("펌프 점검", dict(must_not=[word("시운전"), word("모의")]), "점검")),
        plan(goal("펌프 점검", dict(must_not=[both(word("시운전"), word("모의"))]), "점검")))
    add("온도 압력 진동 중 서로 다른 두 항목 이상이 있는 로그",
        {"G": doc("온도 압력"), "X": doc("온도 온도 온도")},
        "세 종류 중 두 종류 이상", "서로 다른 쌍의 OR도 허용",
        "같은 절을 중복한 최소 일치 수가 종류 수를 보장하지 않는다", "논리 범위 변경",
        plan(goal("두 항목", either(word("온도"), word("온도"), word("압력"), word("진동"), n=2), "온도")),
        plan(goal("두 항목", either(word("온도"), word("압력"), word("진동"), n=2), "온도 압력 진동")))
    add("지난달 발생한 EQ-17 정전", {"G": doc("11월 발생한 정전", day="2026-12-03"),
                                     "X": doc("10월 정전")},
        "발생일 11월, 작성일 무관", "본문 날짜 확인 또는 별도 사건 일자 필드 활용",
        "월 문자열의 근거만 확인하면 작성일 대입도 허용된다", "날짜 오해",
        plan(goal("지난달 정전", both(eq(17), written("지난달")), "정전")))
    add("EQ-17 제작년도 표기 오류", {"G": doc("제작년도 표기 오류"),
                                    "X": doc("표기 오류", day="2025-08-04")},
        "제작년도 표기 오류, 작성일 제한 없음", "제작년도 전체를 어휘 검색",
        "제작년도의 작년을 상대 날짜로 잘못 추출해도 숫자 경계 검사를 통과한다", "날짜 오해",
        plan(goal("작년 표기 오류", both(eq(17), written("작년")), "표기 오류")),
        plan(goal("제작년도 오류", eq(17), "제작년도 표기 오류")))
    add("EQ-17 밸브 교환", {"G": doc("EQ-17 밸브 교환"), "X": doc("EQ-1 밸브 교환", 1)},
        "EQ-17 전체 ID에 해당", "정확한 설비 메타데이터 또는 전체 ID 확인",
        "본문 필수어는 ID 메타데이터와 달리 잘린 EQ-1도 허용한다", "부분 문자열 근거",
        plan(goal("밸브 교환", {"match_phrase": "EQ-1"}, "교환")),
        plan(goal("밸브 교환", eq(17), "교환")))
    add("지난달 작성한 윤활 기록 중 ‘예약’ 미포함",
        {"G": doc("윤활"), "A": doc("윤활 작업"), "X": doc("윤활 예약"),
         "Y": doc("윤활", day="2026-12-01")},
        "11월 작성 및 예약 단어 없음", "달력 범위와 별도 단어 배제",
        "작성 시점과 명시적 단어 배제는 함께 적용 가능하다", "범위와 배제",
        plan(goal("윤활", dict(filter=[written("지난달")], must_not=[{"match_phrase": "예약"}]), "윤활")),
        sets=[["G"], ["A"]])

    group = "질의 분해"
    add("동일 기록에 압력과 누설 모두 명시", {"G": doc("압력 누설"), "X": doc("압력 압력"), "Y": doc("누설 누설")},
        "한 문서가 두 단어 포함", "단일 교집합 또는 문서 ID 교차 검사",
        "하나의 문서 조건을 두 목적으로 나누면 양쪽 첫 후보 모두 불충분하다", "과분해",
        plan(goal("압력", word("압력"), "압력"), goal("누설", word("누설"), "누설")),
        plan(goal("압력 누설", both(word("압력"), word("누설")), "압력 누설")))
    pair = [["G", "H"]]
    add("EQ-17 트립 이력과 EQ-28 진동 이력을 각각 찾아줘",
        {"G": doc("트립"), "H": doc("진동", 28), "X": doc("트립 진동", 45)},
        "17번 트립과 28번 진동의 근거 한 건씩", "설비별 분기 또는 두 쌍의 OR 후 다양화",
        "상호 배타적 단일 설비 키를 AND로 결합하면 0건이다", "미분해",
        plan(goal("두 설비", both(eq(17), eq(28)), "트립 진동")),
        plan(goal("트립", eq(17), "트립"), goal("진동", eq(28), "진동")), pair)
    add("지난달 작성된 EQ-17 윤활 기록과 EQ-28 세척 기록 각각 확인",
        {"G": doc("윤활"), "H": doc("세척", 28), "X": doc("세척 세척", 28, "2026-10-15")},
        "두 기록 모두 11월 작성", "상위 공통 날짜 필터 또는 각 분기에 날짜 복제",
        "두 번째 목적에 공통 기간이 없으면 다른 달 기록이 끼어든다", "공통 제약 누락",
        plan(goal("윤활", both(eq(17), written("지난달")), "윤활"), goal("세척", eq(28), "세척")),
        plan(goal("윤활", both(eq(17), written("지난달")), "윤활"),
             goal("세척", both(eq(28), written("지난달")), "세척")), pair)
    add("EQ-17 개조 기록과 그 설비의 시운전 기록을 따로",
        {"G": doc("개조"), "H": doc("시운전"), "X": doc("시운전 시운전", 63)},
        "그 설비도 EQ-17", "두 목적에 동일 ID 제한 또는 두 번째 결과 대조",
        "지시어의 선행 ID를 복원하지 않으면 다른 설비 시운전이 섞인다", "공통 제약 누락",
        plan(goal("개조", eq(17), "개조"), goal("시운전", {}, "시운전")),
        plan(goal("개조", eq(17), "개조"), goal("시운전", eq(17), "시운전")), pair)
    add("EQ-17의 배관과 EQ-23의 전기 점검 이력을 각각",
        {"G": doc("배관 점검"), "H": doc("전기 점검", 23),
         "X": doc("전기 점검"), "Y": doc("배관 점검", 23)},
        "배관은 17번, 전기는 23번", "두 쌍의 논리합과 결과별 설비 검사",
        "질의에 둘 다 실재하는 ID는 목적 간 맞바뀌어도 허용된다", "목적 간 오결합",
        plan(goal("배관", eq(23), "배관"), goal("전기", eq(17), "전기")),
        plan(goal("배관", eq(17), "배관"), goal("전기", eq(23), "전기")), pair)
    add("EQ-17 최초 정지 보고와 그 다음날 작성한 정비 일지",
        {"G": doc("최초 정지 보고 11월 4일"), "H": doc("정비 일지", 17, "2026-11-05"),
         "X": doc("정비 일지 정비", 17, "2026-11-07")},
        "첫 보고에서 날짜 획득 후 11월 5일 일지", "두 단계 조회 또는 날짜별 결합",
        "unresolved 표시는 날짜를 후속 질의에 바인딩하지 않는다", "선행 결과 미결합",
        plan(goal("최초 정지", eq(17), "정지"), goal("정비", eq(17), "정비 일지"),
             unresolved=["최초 정지 다음날"]), sets=pair)
    add("냉각수 누출 보고에서 교체한 부품과 같은 부품의 입고 기록",
        {"G": doc("냉각수 누출 보고 부품 P7 교체"), "H": doc("P7 입고"), "X": doc("P9 입고 입고")},
        "보고서의 P7과 동일한 부품 입고", "첫 결과에서 부품 추출 후 재검색 또는 결과 조인",
        "첫 문서 부품 번호가 두 번째 목적에 전달되지 않는다", "선행 결과 미결합",
        plan(goal("누출 보고", word("누출"), "누출"), goal("입고 기록", word("입고"), "입고"),
             unresolved=["교체한 부품 번호"]), sets=pair)
    add("EQ-17의 급유와 세척 일지를 각각",
        {"G": doc("급유"), "H": doc("세척"), "X": doc("급유 세척", 41)},
        "두 작업 모두 17번", "공통 ID 적용 후 두 작업별 결과 분리",
        "생략된 주체를 양쪽에 복사하면 타 설비의 종합 일지를 피한다", "공통 제약 보존",
        plan(goal("급유", eq(17), "급유"), goal("세척", eq(17), "세척")), sets=pair)
    return rows


def run(c):
    class Replay(MiniIndex):
        def chat(self, system, user):
            return json.dumps(self.fixed, ensure_ascii=False)

    client = Replay([dict(d, _id=i) for i, d in c["docs"].items()])
    cfg = load_config(ROOT / "config.example.json")

    def search(fixed):
        client.fixed = fixed
        rows, trace = run_arm(cfg, client, c["id"], c["query"], date.fromisoformat(c["as_of"]),
                              "raw" if fixed is None else "planned", mode="bm25", pool=c["pool"],
                              k=c["k"], offline=True)
        if trace["issues"] or trace["plan_failure"]:
            raise RuntimeError(trace)
        return [s.split("/", 1)[1] for s in rows[0]["ranked"]], trace["status"]

    raw, _ = search(None)
    hits, state = search(c["plan"])
    ok = any(set(g) <= set(hits) for g in c["sets"])
    obs = f"{state}, 상위 {c['k']}건 {hits} (원문 {raw})"
    if c["reference"]:
        control, _ = search(c["reference"])
        obs += f", 대조 계획 {control}"
    return dict(status="PASS" if ok else "FAIL", observed=obs, cause=c["cause"],
                raw=raw, hits=hits, k=c["k"])
