"""고정 계획과 벡터를 실제 pilot에 주입한다. 정답은 검색 입력에 포함하지 않는다."""
import json

from gemma_es.demo import ACL, REF, example_config
from gemma_es.engine import SearchEngine
from run_pilot import run_arm
from tests.mini_index import MiniIndex

X, Y, Z, MID = [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]


def doc(body, vec, equipment="EQ-31", **extra):
    return dict(body=body, embedding=vec, equipment_id=equipment, tenant="a", **extra)


def asset(name="EQ-31"):
    return dict(field="equipment", op="eq", value=name)


def goal(need, rank, scope=None):
    if isinstance(rank, str):
        rank = dict(match=rank)
    return dict(need=need, rank=rank, scope=scope or {}, verify=[])


def cases():
    rows = []

    def add(query, docs, goals, vectors, sets, conflicts, expected, allowed,
            hypothesis, mechanism, pool=8, k=1, raw=X):
        rows.append(dict(
            id=f"H{len(rows)+1:02}", tier="B", group="하이브리드", query=query,
            docs=docs, sets=sets, conflicts=conflicts, expected=expected, allowed=allowed,
            hypothesis=hypothesis, mechanism=mechanism, pool=pool, k=k,
            raw_vector=raw, goal_vectors=vectors, plan=dict(goals=goals, unresolved=[])))

    for terms, query, good, bad, expression in [
        ("OIL 누유", "EQ-31 본문에 OIL 누유 두 단어가 모두 있는 기록",
         "OIL 누유", "냉각수 누유", dict(field="body", match="OIL 누유", operator="and")),
        ("정기 점검", "EQ-31 경보 중 정기 점검 문구 제외",
         "경보 조치", "정기 점검 경보", dict(must=[dict(match="경보")],
                                      must_not=[dict(match_phrase="정기 점검")])),
    ]:
        for hard in [False, True]:
            scope = dict(filter=[asset()], must=[expression]) if hard else asset()
            add(query,
                {"A": doc(bad, Y), "B": doc(good, X)},
                [goal(terms + " 관련 기록", expression, scope)], [Y],
                [["B"]], ["A"], "설비와 본문 조건을 충족한 B만 반환",
                "양쪽 경로에 공통 필터 또는 결과 단계에서 강제",
                ("공통 scope가 오답을 차단하는가" if hard else
                 "rank 제한만으로 Dense에서 올라온 위반 문서를 막을 수 있는가"),
                "rank 제약의 Dense 미적용", k=2)

    for name, topic, fault in [("EQ-51", "공압", "저하"), ("EQ-52", "펌프", "과열")]:
        for pool in [4, 8]:
            # 어휘 A>B, 벡터 C>B. 두 경로 모두 2위인 B는 1칸씩만 받으면 사라진다.
            add(f"{name} {topic} {fault}",
                {"A": doc(f"{topic} 정상", Z, name, title=f"{topic} {topic}"),
                 "B": doc(f"{topic} {fault}", MID, name),
                 "C": doc("전기 차단", X, name)},
                [goal(f"{topic} {fault} 사례", f"{topic} {fault}", asset(name))], [X],
                [["B"]], ["A", "C"], "두 조건을 모두 만족한 B를 1위로 회수",
                "조건별 교집합 또는 양쪽 경로에서 2위까지 탐색",
                "동일 예산에서 복구 전용 경로에 슬롯을 써서 공통 2위가 사라지는가",
                "경로별 슬롯 분할", pool=pool)

    # 두 문서가 서로 다른 질의에서 어휘·벡터 1위를 모두 얻어 RRF 동점.
    for query, rewrite, wanted, other, raw_wins in [
        ("PLC 백업", "전원 예비", "PLC 백업 완료", "전원 예비 배터리", True),
        ("인버터 Trip", "출장", "인버터 Trip 과전류", "출장 복귀", True),
        ("회전축 정렬", "얼라인먼트", "모터 회전축 얼라인먼트 조정", "회전축 정렬 예정", False),
        ("누전 검사", "절연저항", "누전 확인용 절연저항 측정", "누전 검사 취소", False),
    ]:
        question = query + (" 로그" if raw_wins else " 실제 작업 기록")
        a, b = (wanted, other) if raw_wins else (other, wanted)
        gold, distractor = ("A", "B") if raw_wins else ("B", "A")
        add(question, {"A": doc(a, X), "B": doc(b, Y)},
            [goal(rewrite + " 검색", rewrite)], [Y], [[gold]], [distractor],
            f"{wanted} 최우선", "실제 작업 대상과 완료 여부로 재판정",
            "원문과 재작성의 양쪽 1위가 다를 때 문서 ID가 결과를 좌우하는가",
            "원문 병합 동점")
        rows[-1]["swap_ids"] = ["A", "B"]

    for first in [False, True]:
        before = goal("시운전 일지", "시운전", asset("EQ-12"))
        after = goal("점검 이력", "점검", asset("EQ-13"))
        add("EQ-12 시운전 한 건과 EQ-13 주야간 점검 각 한 건",
            {"A": doc("시운전 완료", X, "EQ-12"),
             "B": doc("시운전 완료 사본", MID, "EQ-12"),
             "C": doc("주간 점검", Y, "EQ-13"),
             "D": doc("야간 점검", MID, "EQ-13")},
            [after, before] if first else [before, after], [Y, X] if first else [X, Y],
            [["A", "C", "D"], ["B", "C", "D"]], [],
            "시운전 원본 또는 사본 하나와 점검 두 건 모두 필요", "사건 단위 중복 제거 또는 목적별 필요량 반영",
            "목적 순서가 홀수 K의 마지막 슬롯을 정해 중복 기록이 독립 근거를 밀어내는가",
            "균등 순환과 중복 사건", pool=12, k=3)

    for strict in [False, True]:
        def issue(word):
            scope = dict(match=word) if strict else {}
            return goal(word + " 고장", word + " 고장", scope)

        add("모터 고장 및 밸브 고장 각 한 건씩",
            {"A": doc("고장 고장 고장 센서", MID, title="고장 고장"),
             "B": doc("모터 고장", [1, 0, 2]), "C": doc("밸브 고장", [0, 1, 2])},
            [issue("모터"), issue("밸브")], [X, Y], [["B", "C"]], ["A"],
            "두 설비별 근거를 모두 확보", "설비별 필수어 또는 후단의 사건별 할당",
            "동일한 상위 오답이 두 목적에 걸쳐 선점하면 K가 목적 수와 같아도 한 목적이 누락되는가",
            "목적 간 공통 오답", pool=18, k=2)
    # 동일한 현상을 제목과 본문에 모두 기재하되 실제로는 발생하지 않은 오답.
    for name, topic, fault in [("EQ-61", "유압", "급락"), ("EQ-62", "모터", "과전류")]:
        for pool in [4, 8]:
            add(f"{name} {topic} {fault} 발생",
                {"A": doc(f"{topic} {fault} 없음", Z, name, title=f"{topic} {fault}"),
                 "B": doc(f"{topic} {fault}", MID, name),
                 "C": doc("경광등 파손", X, name, title="야간 인수인계")},
                [goal(f"{topic} {fault} 사례", f"{topic} {fault}", asset(name))], [X],
                [["B"]], ["A", "C"], "실제 이상이 발생한 B를 1위로 회수",
                "부정 근거 판별 또는 공통 2위 보존",
                "제목에 두 어휘가 모두 있는 명시적 부정이 경로 분할 시 정답을 밀어내는가",
                "경로별 슬롯 분할", pool=pool)
    return rows


class Fixed:
    def __init__(self, c):
        self.plan = c["plan"]
        self.index = MiniIndex([dict(d, _id=i) for i, d in c["docs"].items()])
        self.vec = {c["query"]: c["raw_vector"]}
        for g, v in zip(self.plan["goals"], c["goal_vectors"], strict=True):
            self.vec[g["need"]] = v

    def chat(self, system, user):
        return json.dumps(self.plan, ensure_ascii=False)

    def embed(self, text):
        return self.vec[text]

    def search(self, body):
        return self.index.search(body)


def run(c):
    cfg = dict(example_config(), window=50)

    def arm(name):
        (row,), trace = run_arm(cfg, Fixed(c), c["id"], c["query"], REF, name,
                                pool=c["pool"], k=c["k"], user_filters=ACL, offline=True)
        if trace["issues"] or trace["plan_failure"] or row["requested_slots"] != c["pool"]:
            raise RuntimeError(trace)
        return [x.split("/", 1)[1] for x in row["candidates"]], trace

    base, _ = arm("raw")
    ranked, trace = arm("planned")
    k = c["k"]
    raw, hits = base[:k], ranked[:k]
    evidence = any(set(s) <= set(hits) for s in c["sets"])
    wrong = sorted(set(c["conflicts"]) & set(hits))
    success = evidence and not wrong
    slots = list(trace["request_sizes"].values())
    detail = f"슬롯 {slots}, 계획 후보 {ranked}, 상위 {k} 중 오답 {wrong}"
    if "swap_ids" in c:
        # 이 네 사례는 네 요청에 동일량을 배정한다. 같은 창에서 병합 전 순위도 복원한다.
        if len(set(slots)) != 1:
            raise ValueError("병합 순위 비교에는 동일 크기 창 필요")
        engine = SearchEngine(dict(cfg, window=slots[0], top_k=slots[0]), Fixed(c))
        out = engine.search(c["query"], plan=c["plan"], as_of=REF, user_filters=ACL)
        if [h["_id"] for h in out["hits"]] != ranked[:slots[0]]:
            raise RuntimeError("pilot과 동일 창 재실행 순위 불일치")
        own = out["goals"][0]["own_top"][0]["_id"]
        scores = [h["goals"]["g1"]["rrf_score"] for h in out["hits"]]
        detail += f", 병합 전 목적 1위 {own}, 병합 후 RRF {scores[0]:.6f}/{scores[1]:.6f}"
        a, b = c["swap_ids"]
        swapped = dict(c, docs={b: c["docs"][a], a: c["docs"][b]})
        swap_result = SearchEngine(engine.cfg, Fixed(swapped)).search(
            c["query"], plan=c["plan"], as_of=REF, user_filters=ACL)
        swapped_id = swap_result["hits"][0]["_id"]
        original_id = {a: b, b: a}[swapped_id]
        detail += f", ID만 뒤바꾸면 1위는 기존 {original_id} 문서"
    if not evidence:
        detail += " (근거 부족)"
    return dict(status="PASS" if success else "FAIL", cause=c["mechanism"],
                observed=detail, raw=raw, hits=hits, k=k)
