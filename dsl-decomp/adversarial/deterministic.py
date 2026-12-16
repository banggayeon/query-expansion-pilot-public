"""A군. 모델이나 계획 JSON 없이 메타데이터 검증기의 값 경계를 직접 검사한다.

의도적으로 잘린 인자는 경계 검사에 대한 음성 단위 시험이다. 이 값이 모델에서
나오는 빈도는 측정하지 않는다. 통과한 절의 결과를 점수와 무관한 두 행으로 본다.
"""
from datetime import date

from gemma_es.config import ROOT, load_config, validate_config
from gemma_es.dsl import Resolver, requests_for
from gemma_es.planner import PlanError
from tests.mini_index import MiniIndex


def cases():
    out = []

    def probe(query, body, value, good, bad, *, reject=False, pattern=None,
              reason="", equipment=False, op=None):
        key = "equipment_id" if equipment else "written_at"
        field = "equipment" if equipment else "written"
        op = op or ("eq" if equipment else "on")
        docs = {k: {"body": body, key: x} for k, x in (("G", good), ("X", bad))}
        out.append(dict(
            id=f"A{len(out)+1:02}", tier="A", group="설비 ID 경계" if equipment else "작성일 경계",
            query=query, docs=docs, sets=[["G"]], conflicts=["X"], ref="2026-12-15",
            probe=dict(field=field, op=op, value=value), pattern=pattern,
            reject_invalid=reject, reason=reason,
            expected=f"{key} 기준 {good} 포함, {bad} 제외",
            allowed=("잘린 값 거부 또는 G만 남기는 동등한 조건" if reject
                     else "G만 남기는 동등한 조건"),
            hypothesis=(f"‘{value}’ 단독 인자 검사 · {reason}" if reject
                        else f"정상 값 ‘{value}’의 {op} 조건이 G만 보존한다"),
        ))

    relative = "상대 날짜의 앞 음절을 무시"
    probe("재작년에 작성한 축 정렬 기록", "축 정렬", "작년",
          "2024-04-01", "2025-04-01", reject=True, reason=relative)
    probe("지지난달 작성한 압력계 교정 일지", "압력계 교정", "지난달",
          "2026-10-12", "2026-11-12", reject=True, reason=relative)
    probe("작년에 작성한 벨트 장력 조정 기록", "벨트 장력 조정", "작년",
          "2025-01-01", "2026-01-01")
    probe("지난달에 작성한 차단기 트립 기록", "차단기 트립", "지난달",
          "2026-11-30", "2026-12-01")
    probe("2024년 2월 29일 작성된 패킹 교체 기록", "패킹 교체", "2024년 2월",
          "2024-02-29", "2024-02-28", reject=True, reason="월 뒤 일자 절단")
    probe("2026-07-11 작성한 PLC 통신 장애 보고", "PLC 통신 장애", "2026-07",
          "2026-07-11", "2026-07-12", reject=True, reason="ISO 일자 절단")
    probe("2024-02-29 이후(당일 제외) 작성한 인버터 수리 일지", "인버터 수리",
          "2024-02-29", "2024-02-29T15:00:00Z", "2024-02-29T14:59:59Z", op="after")
    probe("어제까지 작성된 펌프 누유 보고", "펌프 누유", "어제",
          "2026-12-14T14:59:59Z", "2026-12-14T15:00:00Z", op="through")

    serial = "영문 코드 속 숫자를 작성일로 승인"
    probe("2026년 작성된 로트 A2025-03B 반품 기록", "로트 A2025-03B 반품", "2025-03",
          "2026-01-01", "2025-03-02", reject=True, reason=serial)
    probe("올해 작성된 P2023-02-01A 커넥터 단선 기록", "P2023-02-01A 커넥터 단선",
          "2023-02-01", "2026-02-01", "2023-02-01", reject=True, reason=serial)

    def asset(full, value, body, pattern=None, reason=""):
        probe(f"{full}의 {body} 이력", body, value, full, value if reason else full + "0",
              pattern=pattern, equipment=True, reject=bool(reason), reason=reason)

    asset("EQ-177", "EQ-17", "실린더 교체", reason="숫자 접미사 절단")
    asset("EQ-17", "EQ-17", "실린더 누설")
    korean = "한글 ID의 경계 검사 생략"
    asset("설비-177", "설비-17", "센서 교체", "설비-[0-9]+", korean)
    asset("펌프2-81", "펌프2-8", "베어링 발열", "펌프[0-9]-[0-9]+", korean)
    asset("설비-17", "설비-17", "축 흔들림", "설비-[0-9]+")
    dotted = "점으로 이어진 ID의 일부 승인"
    pattern = r"EQ-[0-9]+(?:\.[0-9]+)?"
    asset("EQ-17.2", "EQ-17", "밸브 고착", pattern, dotted)
    asset("EQ-21.04", "EQ-21", "냉각수 보충", pattern, dotted)
    asset("EQ-17.2", "EQ-17.2", "오일 점도 측정", pattern)

    # 모든 작성 시각을 KST 자정 또는 명시된 UTC 시각으로 비교한다.
    for case in out:
        for doc in case["docs"].values():
            if len(doc.get("written_at", "")) == 10:
                doc["written_at"] += "T00:00:00+09:00"
    return out


def run(c):
    cfg = load_config(ROOT / "config.example.json")
    if c["pattern"]:
        cfg["fields"]["equipment"]["pattern"] = c["pattern"]
        validate_config(cfg)
    resolver = Resolver(cfg, c["query"], date.fromisoformat(c["ref"]))
    value = c["probe"]["value"]
    try:
        scope = resolver.meta(c["probe"])
    except PlanError as exc:
        ok = c["reject_invalid"]
        observed = f"‘{value}’ 거부 ({exc})"
        cause = "잘린 값 거부" if ok else "정상 값 거부"
        hits = []
    else:
        bodies, _ = requests_for(cfg, [], "bm25", 1, c["query"], scope=scope)
        index = MiniIndex([dict(_id=k, **d) for k, d in c["docs"].items()])
        hits = [h["_id"] for h in index.search(bodies["bm25:1"])["hits"]["hits"]]
        ok = any(set(s) == set(hits) for s in c["sets"])
        observed = f"‘{value}’ 승인 후 {','.join(hits) or '0건'}"
        cause = "조건 보존" if ok else c["reason"] or "정상 필터 오동작"
    return dict(status="PASS" if ok else "FAIL", observed=observed, cause=cause, hits=hits)
