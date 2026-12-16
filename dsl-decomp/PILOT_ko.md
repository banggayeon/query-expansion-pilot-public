# 쿼리 분해와 DSL 생성 효과를 구분하는 검색 실험

## 1. 먼저 확인할 것

시스템이 찾은 후보와 원문 질문의 조건을 충족한 문서를 구분한다. 첫 실험은 원문 검색, 단일 목적 DSL, 필요할 때만 분해하는 DSL을 비교한다. 문서 내용을 읽어야 판단할 조건의 검증은 별도 실험이다. 이 패키지는 근거 문서 후보를 반환한다. 앞선 결과에서 값을 추출해 다시 검색하거나 최종 답을 작성하지 않는다.

### 외부 연결 없이 재현하기

Python 3.10 이상 표준 라이브러리를 사용한다. 압축을 푼 뒤 run_pilot.py가 있는 폴더에서 실행한다. 결과 경로는 매번 새 이름을 쓴다.

```sh
python -B -m unittest discover
python -B run_pilot.py --demo --verify --out demo_out
python -B pilot/evaluate.py examples/pilot_gold.jsonl demo_out/runs.jsonl --baseline raw --out demo_out/report
```

99개 검사는 로컬 모의 HTTP 서버를 포함한다. 데모는 합성 문서 14건과 질문 3건, 고정 계획·벡터를 쓰고 리셋 질문의 판정 두 건을 미리 지정한다. 비교 질문의 검증 응답은 전부 미확인이다. 이 결과는 실행 과정만 검증한다. 실서버 한국어 분석기나 Gemma의 성능을 보여주지 않는다.

| 확인한 질문 | 원문 하이브리드 | 선택적 분해 후 | 본문 검토 후 |
|---|---|---|---|
| 날짜·구문·제외 조건 | N1과 N2가 1·5위 | N1·N2만 남음 | 검토 조건 없음 |
| 두 설비의 서로 다른 현상 | H1과 V1이 1·3위 | V1·H1이 1·2위 | 미확인으로 순서 유지 |
| 리셋 외의 조치로 복구 | R1·R2가 1·2위 | R1·R2가 1·2위 | R1은 1위 유지, 리셋 성공인 R2는 10위 |

세 방식 모두 상위 10건에서 3문항의 지정 근거를 모두 확보했다. 상위 3건에 명시적으로 어긋나는 문서가 포함된 문항은 각각 3건, 1건, 0건이다. 두 조건부 검색에서는 한 문항이 2건만 반환됐다. conflict_full@3과 filled@3도 함께 읽는다. 비교 데모는 기존 AND 표현을 고정해 same_field_and 경고가 1개 실행에서 발생한다. 통합 결과는 examples/replay/report, 세부 사항은 examples/replay/diagnostics.jsonl에 있다.

## 2. 사내에서 비교하기

1. README.md의 연결 설정을 따라 승인된 엔드포인트, 필드, 모델, 접근 범위를 지정한다. config.example.json은 예시이며 접근 제한을 대신하지 않는다. 서버에서 사용자별 필터를 강제하면 CLI는 중단된다. 인증한 서버 코드에서 run_arm의 user_filters를 지정한다. 질문 파일에서 권한을 받지 않는다.
2. `python -B -m gemma_es check`로 매핑을 확인한다. `python -B -m gemma_es trial --debug`는 실제 계획 모델을 3회 호출한다. 실데이터 전에는 합성 질문의 필터와 verify 항목을 읽어본다. 벡터를 쓸 수 없으면 check와 실험에 모두 `--mode bm25`를 사용한다.
3. 동일 시점, 동일 권한으로 질문과 정답을 분리해 준비한다. 처음에는 정답을 확인한 사례 10건 정도로 누락 지점을 찾는다. ID·약어, 표현 불일치, 동일 사건의 여러 조건, 독립 비교, 선행 결과 의존을 각각 2건으로 구성하면 된다. 의존형은 미지원 범위를 기록한다. 문서를 읽고 확인한 대체 근거 묶음도 등록한다.
4. 질문 파일에는 qid와 query만 허용한다. 여기서 원문 ID는 실제 ES 문서의 `_index/_id` 조합을 쓴다. 별칭 대신 검색 결과의 인덱스명을 사용한다. 청크 인덱스는 정답과 실행 결과 양쪽을 같은 부모 문서 ID로 매핑하고 중복을 제거한 뒤 채점해야 한다. 현재 자동 매핑은 없다.

questions.jsonl의 한 줄 예시

```json
{"qid":"q1","query":"EQ-17에서 온도 알람을 리셋 이외의 조치로 해결한 사례를 찾아줘"}
```

gold.jsonl의 한 줄 예시. 실제 값으로 바꾼다. conflicts는 검수하지 않았으면 생략한다.

```json
{"qid":"q1","group":"부정 범위","sets":[["notes/R1"],["notes/R3","notes/R4"]],"conflicts":["notes/R2"]}
```

아래 명령은 실제 연결을 사용한다. 기준일은 평가 시점에 맞춘다. 기본 비교는 문서 본문을 검증 모델에 보내지 않는다.

```sh
python -B run_pilot.py --input questions.jsonl --config config.json --as-of 2026-12-15 --include-single --out run1
python -B pilot/evaluate.py gold.jsonl run1/runs.jsonl --baseline raw --out run1/report
```

본문을 전송할 수 있는 사내 모델에 한해 첫 명령에 `--verify --check-depth 20`을 추가하고 새 출력 경로를 사용한다. 같은 실행의 planned, planned_checked를 비교한다. 계획을 다시 생성한 서로 다른 실행 간 차이를 검증 효과로 간주하지 않는다. 검토 대상은 설정된 text_fields와 반환된 _source가 겹치는 텍스트다. 옵션을 끄면 검토 호출은 0회다.

| 시스템 | 질의당 계획 호출 | 비교하는 효과 |
|---|---:|---|
| raw | 0 | 원문만 사용한 기준선. 사내 현행 시스템과 차이가 있다면 현행 결과를 별도 시스템으로 함께 채점 |
| single | 1 | max_goals=1로 제한한 계획. --include-single로 선택 |
| planned | 1 | 독립 목적 최대 3개. single과의 차이로 분해의 이득·퇴행을 점검 |
| planned_checked | planned와 공유 | 같은 후보의 순서만 재검토. --verify로 선택 |

기본 검토 범위는 상위 10건, 추가 모델 호출 최대 2회다. 이 경우 상위 10건의 집합이 그대로여서 hit@10은 변하지 않는다. 순위 변화는 conflict@3에서 확인한다. 깊이 20을 선택하면 최대 4회, 5개 문서·목적 조합씩 검토한다. 문서가 여러 목적에 걸치면 일부는 미확인으로 남을 수 있다. 판정의 인용 구절이 실제 텍스트에 존재해도 논리적 의미가 맞는지는 별도 검수가 필요하다. 상세 규칙은 VERIFY_ko.md에 있다.

## 3. 예산과 실패 해석

- run_pilot.py는 계획을 먼저 확정한 뒤 총 40개 요청 슬롯을 중복 요청을 제외한 경로에 균등 배분한다. 나머지는 원문부터 한 칸씩 준다. 원문 Hybrid는 20+20, 한 목적 Hybrid는 보통 10씩 4회다. 원문과 목적별 검색이 같으면 요청을 재사용한다. 경로 안에서 짧게 반환된 수량은 재할당하지 않는다. 후보 예산은 `--pool-k`, 최종 크기는 `--k`로 두 명령에 같은 값을 지정한다. pool-k는 config.window 이하여야 한다.
- requested_slots는 사전에 배정한 상한, returned_slots는 수신된 정상 경로의 중복 제거 전 합이다. searches, embedding_calls, llm_calls는 클라이언트 호출 시도 수다. 동일 슬롯 수가 동일 계산 비용을 의미하지 않는다. planned_checked의 비용은 재사용한 검색까지 포함한 누적치다. planned와 합산하지 않는다. 기본 검색 CLI는 원문 검색과 계획을 병렬화하므로 이 비교 실행기의 지연과 다르다.
- candidates는 순위 선택에 실제로 쓰인 고유 후보 목록이다. 제약을 우회할 수 있는 원문 복구 전용 문서는 제외하며 diagnostics.jsonl의 recovery_only에 따로 남긴다. 거기에만 정답이 있으면 제약 또는 후보 결합을 점검한다.
- 일반 search에서 잘못된 계획은 fallback과 빈 hits, 별도 recovery_hits로 표시한다. 실험 실행기는 서비스가 원문으로 복귀하는 정책을 가정해 fallback_raw로 실제 원문 결과를 채점한다. 계획 실패율을 함께 확인한다. 전체 경로 실패나 권한 오류로 중단된 폴더는 채점하지 않는다.
- own_state와 own_count는 원문 병합 전 목적별 검색 결과다. baseline_only는 해당 목적 결과가 없어 원문으로만 채웠다는 뜻이다. reused는 두 경로가 같은 물리 요청을 쓴 경우다. own_count는 원문 대비 증가량으로 해석할 수 없다.
- warnings의 must_not_match는 부정 범위, same_field_and는 제목·본문에 나뉜 단어의 누락 가능성, empty_source는 원문 필드 문제를 나타낸다. 의도한 검색일 수 있어 자동 수정하지 않는다. ok도 문서가 실제로 조건을 만족한다고 보장하지 않는다.
- 보고서에서 candidate_miss가 많으면 후보 확보와 과잉 필터부터, ranking_miss가 많으면 같은 후보의 정렬부터 점검한다. budget_miss는 확보한 충분 집합이 최종 크기보다 큰 경우다. 0건의 충돌률은 미정으로 둔다. n_fallback, n_partial, n_check_incomplete, empty_rate를 함께 비교한다. 질의별 승패와 조건 누락 사례를 우선 검토한다.
- 통합 데모와 pilot 폴더의 기존 4문항 예시는 서로 다른 자료다. 정답과 실행 결과를 섞지 않는다. 세부 지표 정의는 pilot/README.md, 후속 실험 아이디어는 pilot/experiment_ko.md에 있다. 일반 검색 결과, 설정, 진단 문서 ID는 승인된 환경에 보관한다.
