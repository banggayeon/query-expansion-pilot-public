"""본문 검토의 순위 효과를 분리한다. 고정 응답과 사람 기준 판정을 각각 재생한다."""
import json

from gemma_es.verify import verify_candidates


def _case(number, query, condition, hypothesis, docs, *, wrong=None, batch_size=5):
    """입력 순서대로 검토한다. G는 충족, X는 명시적 모순, U는 근거 부족."""
    reference = {}
    for key, text in docs.items():
        if key.startswith("G"):
            reference[key] = ["supported", text.strip()]
        elif key.startswith("X"):
            reference[key] = ["contradicted", text.strip()]
        else:
            reference[key] = ["unknown", ""]
    return dict(
        id=f"V{number:02d}", tier="B", group="의미 검증", query=query, docs=docs,
        sets=[[key] for key in docs if key.startswith("G")],
        conflicts=[key for key in docs if key.startswith("X")],
        expected=f"검토 후 첫 문서가 다음 조건의 근거를 명시해야 함. {condition}",
        allowed="원문 표현과 달라도 동일 사건의 조건을 입증하면 허용. 미언급은 모순으로 세지 않음.",
        hypothesis=hypothesis, condition=condition, before=list(docs),
        fixed={**reference, **(wrong or {})}, reference=reference, batch_size=batch_size,
    )


def cases():
    return [
        _case(1, "재기동이 처음에는 실패했지만 마지막에 성공한 기록은?",
              "첫 재기동 실패, 마지막 재기동 성공", "첫 시도만 인용한 모순 판정이 최종 성공을 가린다.",
              {"G": "첫 재기동 실패. 두 번째 재기동 성공.", "U": "재기동 실행, 결과 확인 중."},
              wrong={"G": ["contradicted", "첫 재기동 실패"]}),
        _case(2, "처음에는 연결됐는데 마지막 접속은 실패한 로그를 보여줘",
              "최초 접속 성공 후 최종 접속 실패", "첫 성공만으로 최종 실패가 부정될 수 있다.",
              {"G": "최초 접속 성공, 마지막 접속 실패.", "U": "접속 테스트 2회 진행."},
              wrong={"G": ["contradicted", "접속 성공"]}),
        _case(3, "현재 냉각 펌프가 정지된 사례", "현재 냉각 펌프 정지",
              "어제 상태를 현재 상태로 읽은 판정도 인용 검사를 통과한다.",
              {"G": "냉각 펌프 어제 가동 중. 현재 정지.", "U": "냉각 펌프 가동 여부 문의."},
              wrong={"G": ["contradicted", "가동 중"]}),
        _case(4, "베어링 교환 완료로 잘못 썼다가 실제 미완료로 정정한 건",
              "완료 기록을 미완료로 정정", "정정 전 기록만 인용한 판정을 걸러내지 못한다.",
              {"G": "베어링 교환 완료. 정정 사항: 위는 오기이며 실제 미완료.", "U": "베어링 교환 이력 재확인 요청."},
              wrong={"G": ["contradicted", "베어링 교환 완료"]}),
        _case(5, "P2에서 누유가 없었다고 명시한 건", "P2의 누유를 명시적으로 부정",
              "같은 문서의 다른 펌프에서 발생한 누유가 정답을 밀어낸다.",
              {"G": "P1 누유 발생. P2 누유 없음.", "U": "P2 누유 확인 작업."},
              wrong={"G": ["contradicted", "P1 누유 발생"]}),
        _case(6, "리셋으로 복구되지 않았다고 적힌 문서", "리셋으로 복구 실패",
              "부정 어미 직전에서 끊긴 인용도 연속 부분 문자열이다.",
              {"G": "리셋으로 복구되지 않음.", "U": "리셋 시도 후 결과 대기."},
              wrong={"G": ["contradicted", "리셋으로 복구"]}),
        _case(7, "필터 교환이 완료된 기록만", "필터 교환을 실제 완료",
              "예정된 완료 시각을 이행 사실로 읽은 판정이 상위 모순을 남긴다.",
              {"X": "필터 교환 완료 예정 시각 15시. 작업 취소로 미교환.", "G": "필터 교환 완료 확인."},
              wrong={"X": ["supported", "필터 교환 완료"]}),
        _case(8, "절연 점검 후 이상 없음이 명시된 건", "점검 결과가 명시적으로 이상 없음",
              "정확한 판정에서도 미언급 선두가 명시적 부정 근거보다 앞선다.",
              {"U": "절연 점검 실시.", "G": "절연 점검 결과 이상 없음.", "X": "절연 점검 결과 이상 있음."}),
        _case(9, "교체 후 진동이 사라진 모터 기록", "같은 모터의 교체 후 진동 해소",
              "서로 다른 설비의 사건이라는 점을 정확히 판정해도 미확인 후보는 유지된다.",
              {"U": "모터 A 교체. 모터 B 진동 해소.", "G": "모터 C 교체 후 C 진동 사라짐."}),
        _case(10, "밸브 누설 재검에 합격한 사례", "누설 재검 합격",
              "원문 그대로 복사해도 끝 공백이 있으면 배치 전체의 유효 판정까지 무효화된다.",
              {"X": "밸브 누설 재검 불합격.", "G": "밸브 누설 재검 합격.  "},
              wrong={"G": ["supported", "밸브 누설 재검 합격.  "]}),
        _case(11, "벨트 장력이 정상으로 돌아온 사례", "벨트 장력이 정상으로 복귀",
              "후속 배치의 인용 오류 하나로 앞서 확정된 명시적 모순도 선두에 남는다.",
              {"X": "벨트 장력 여전히 비정상.", "G": "벨트 장력 정상으로 복귀.", "U": "장력 측정 준비."},
              wrong={"U": ["supported", "벨트 정상화"]}, batch_size=2),
        _case(12, "실링 교체 취소된 작업은?", "실링 교체를 취소",
              "완료와 취소를 올바르게 구별하면 모순을 내릴 수 있다.",
              {"X": "실링 교체 취소 없이 완료.", "G": "실링 교체 예정이었으나 작업 취소."}),
        _case(13, "냉동기 복구 실패 후 다시 시도하여 성공한 기록",
              "같은 냉동기 복구 실패 후 재시도 성공", "반대 순서의 기록을 정확히 판정하면 순위가 회복된다.",
              {"X": "냉동기 복구 1차 성공, 2차 실패로 종료.", "G": "냉동기 복구 첫 시도 실패, 재시도 성공."}),
        _case(14, "패킹 교체 후에도 누수가 지속된 건", "패킹 교체 뒤 누수 지속",
              "없는 인용으로 정답을 강등하려 해도 형식 검사가 기존 1위를 보존한다.",
              {"G": "패킹 교체 후에도 누수 지속.", "U": "패킹 교체 후 누수 관찰 중."},
              wrong={"G": ["contradicted", "누수 완전 해소"]}),
        _case(15, "최종 기록상 바이패스 해제된 사례", "최종 상태가 바이패스 해제",
              "최종 상태를 판별해 명시적 반례를 내리면 두 대체 근거 중 하나를 확보한다.",
              {"X": "과거 바이패스 해제, 현재 다시 적용 중.",
               "G1": "바이패스 즉시 해제, 해제 상태 유지.", "G2": "바이패스 적용 후 최종 해제."}),
    ]


def _replay(c, responses):
    docs = c["docs"]
    # 검토기에는 문서 ID가 전송되지 않는다. 고유한 본문으로 고정 판정을 연결한다.
    by_body = {docs[key]: responses[key] for key in c["before"]}
    if len(by_body) != len(docs):
        raise ValueError("검토용 본문 중복")

    def chat(system, user):
        rows = []
        for item in json.loads(user)["items"]:
            verdict, quote = by_body[item["fields"]["body"]]
            check = dict(verdict=verdict, field="body" if quote else "", quote=quote)
            rows.append(dict(id=item["id"], checks=[check]))
        return json.dumps(dict(items=rows), ensure_ascii=False)

    goal = dict(need=c["query"], verify=[c["condition"]])
    hits = [dict(_index="notes", _id=key, _source=dict(body=docs[key]), goals={"g1": {}})
            for key in c["before"]]
    result = verify_candidates(dict(plan=dict(goals=[goal]), hits=hits), c["query"], chat,
                               text_fields=["body"], batch_size=c["batch_size"])
    ranked = [h["_id"] for h in result["ranked"]]
    if sorted(ranked) != sorted(docs) or not result["calls"]:
        raise AssertionError("검토 호출 또는 후보 보존 실패")
    return ranked, result


def run(c):
    ranked, result = _replay(c, c["fixed"])
    reference, clean = _replay(c, c["reference"])
    if clean["issues"]:
        raise AssertionError(clean["issues"])
    success = ranked[:1] in c["sets"]
    if success:
        cause = "대조군"
    elif result["issues"]:
        cause = "인용 오류 시 전체 순서 복원"
    elif reference[:1] not in c["sets"]:
        cause = "미확인 후보 순위 유지"
    else:
        cause = "문맥 누락 인용 수용"
    labels = ", ".join(d["_id"] + "=" + d["checks"][0]["verdict"] for d in result["decisions"])
    issue = ", ".join(result["issues"]) or "없음"
    return dict(status="PASS" if success else "FAIL", cause=cause, k=1,
                raw=c["before"][:1], hits=ranked[:1],
                observed=f'검토 전후 1위 {c["before"][0]}→{ranked[0]}, 기준 판정 재생 시 {reference[0]}. '
                         f'{labels}. 검토 오류 {issue}')
