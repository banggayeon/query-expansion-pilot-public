# 통합판 보조 평가

직접 생성 경로가 포함된 버전이다. 아래 내용은 평가 패치 작성 시점의 원본 v2 기준이다. 네 방식의 기본 비교는 DIRECT_ko.md를 따른다. 현행 시스템과의 비교에는 별도 현행 결과가 필요하다.

## 네트워크 없이 검산하기

```bash
python -B -m unittest discover
python -B run_pilot.py --demo --verify --check-depth 20 --out demo_a
python -B -m pilot.paired examples/pilot_gold.jsonl demo_a --kind H5 --out demo_h5
python -B -m pilot.fixed_plan --demo --out demo_b
python -B -m pilot.paired examples/pilot_gold.jsonl demo_b --kind H4 --out demo_h4
python -B pilot/evaluate.py examples/pilot_gold.jsonl demo_a/runs.jsonl --baseline raw --out demo_general
```

전체 테스트에는 로컬 모의 HTTP 서버가 포함된다. 외부 서비스, 실모델, 실제 인덱스를 쓰지 않는다. 합성 응답은 질문별로 고정되어 있다. 기본 데모는 `--include-single`을 지원하지 않는다. H3의 단위 테스트는 실패 시 원문 복귀를 보존하는지 확인하는 용도다.

- H4의 전체 행은 3문항 중 어휘 2건, Dense 3건, 혼합 3건을 완성한다. 공통 계획 호출은 3회다.
- H5는 3건 모두 10위 안에서 완성된다. 전후 세 건 이상 반환한 공통 질문 2개에서 알려진 상위 모순 노출이 1개 줄고 추가 호출은 4회다. `judged`가 없어서 엄격한 모순 비교의 분모는 0이다.
- `verification/`의 CSV는 수식 검산용이다. 지연값은 실행마다 달라지므로 성능 결론에 쓰지 않는다. `V2_Evaluation.xlsx`는 검수와 10문항 첫 실행을 수동 입력하는 별도 파일이다. 소수점 반올림과 누락 처리에 유의한다.

## 사내 실험

다음 명령의 `--input`은 실제 서비스와 연결한다. 원본 설정법에 따라 허용된 환경에서만 실행한다. 아래 날짜는 예시다. 하위 검색 요청 합 40, 최종 10, window 40 이상을 쓴다. `--as-of`는 상대 날짜 계산에 쓰이므로 당시 사용 가능했던 인덱스 스냅샷을 별도 고정한다. 사용자별 필터를 요구하는 환경은 인증된 서버가 `run_pilot.run_arm(..., user_filters=...)`과 `pilot.fixed_plan.run_fixed(..., user_filters=...)`에 필터를 전달해야 한다. 명령줄에서 권한 검사가 중단되면 필터 요건을 유지한다. 서버 통합 시 출력도 아래 파일 형식을 유지한다.

```bash
python -B run_pilot.py --input questions.jsonl --config config.json --as-of 2026-12-15 --mode hybrid --include-single --verify --check-depth 20 --out block_a
python -B -m pilot.paired gold.jsonl block_a --kind H3 --out report_h3
python -B -m pilot.paired gold.jsonl block_a --kind H5 --out report_h5
python -B -m pilot.fixed_plan --input questions.jsonl --config config.json --as-of 2026-12-15 --out block_b
python -B -m pilot.paired gold.jsonl block_b --kind H4 --out report_h4
```

A는 원본 실행 순서를 따른다. 장기 지연 비교에는 캐시와 순서 효과를 교차 통제한 별도의 실행을 사용한다. B는 질문마다 세 모드 실행 순서를 순환한다. A와 B는 계획이 달라질 수 있어 서로 결과를 빼지 않는다. A에서 반복할 사전 지정 질문만 별도 입력으로 만들어 `--verify --check-depth 20`을 빼고 두 차례 실행한다. 같은 사건의 반복은 각기 새 출력 폴더에 두고 독립 질문 수에 더하지 않는다. 원본 A는 계획 원문과 최종 DSL을 저장하지 않는다. 계획 변동을 직접 알려면 같은 실행의 승인된 추적 자료가 필요하다.

치명적 실패로 실행이 중단되면 해당 블록은 불완전하다. 문제 질문을 빼고 채점하지 않는다. 사전에 등록한 중단·복구 규칙으로 전체 블록을 다시 실행하거나 장애 건수와 미판정으로 보고한다. 권한 오류는 검색 품질의 0점과 구별한다. 원문 복귀와 일부 경로 실패가 있는 정상 완료 행은 분석에 포함한다.

## 독립 입력 형식

`questions.jsonl`은 질문 ID와 원문만 받는다. 정답, 사건 유형, 검수 정보는 검색기에 주지 않는다. 아래는 형식용 가상 사례다.

```json
{"qid":"q1","query":"설비 EQ-17의 변경 전 조치와 변경 이후 적용 가능성을 뒷받침하는 기록을 찾아줘."}
```

`gold.jsonl`은 한 줄에 한 질문이다. `sets`의 안쪽은 모두 필요하고 바깥은 대안 관계다. C가 두 사실을 모두 포함하면 A와 B 외에 C도 별도 충분 집합으로 인정한다. 문서 ID는 실행기의 `_index/_id`와 맞춘다.

```json
{"qid":"q1","group":"선행 기록 의존","sets":[["notes/A","notes/B"],["notes/C"]],"conflicts":["notes/X"],"judged":["notes/A","notes/B","notes/C","notes/X","notes/Y"]}
```

- `judged`는 선택 필드다. 검수자가 해당 ID의 관련성·모순과 이 ID들에서 가능한 충분 집합을 빠짐없이 확인했을 때만 기입한다. 상위 결과를 읽지 않고 자동으로 채우면 안 된다. 개별 문서만 읽고 조합 검토를 마치지 못하면 그 범위는 미판정으로 남긴다.
- `conflicts` 생략은 모순 미표시, 빈 배열은 검수한 범위에 모순이 없다는 뜻이다. 근거와 모순을 한 문서가 동시에 담아 ID만으로 판정하기 어려우면 해당 모순 열은 미측정으로 두고 구절별 수동 검토를 별도로 기록한다.
- 무답·해석 유보와 모든 대안이 10건을 초과하는 질문은 이 채점기에 넣지 않는다. 별도 목록에 사유와 발생 건수를 남긴다. 답변 가능한 질문으로 한정한 결과임을 표시한다.

### H1과 H2를 추가할 조건

현행과 직접 생성 경로는 원본 v2에 없다. H1은 같은 권한, 시점, 모델과 예산을 별도로 확인한 뒤 외부 실행의 `external_dir/runs.jsonl`을 아래처럼 제공한다. 예시 수치는 모두 가상이다.

```json
{"qid":"q1","system":"current","candidates":["notes/A"],"ranked":["notes/A"],"requested_slots":40,"returned_slots":1,"searches":1,"embedding_calls":0,"llm_calls":0,"latency_ms":21}
{"qid":"q1","system":"direct","candidates":["notes/A","notes/B"],"ranked":["notes/A","notes/B"],"requested_slots":40,"returned_slots":2,"searches":1,"embedding_calls":0,"llm_calls":1,"latency_ms":81}
```

```bash
python -B -m pilot.paired gold.jsonl external_dir --kind H1 --out report_h1
```

H1은 매 질문에 양쪽 행이 모두 필요하다. 호출 수에는 실패한 클라이언트 시도도 포함한다. 원시 반환 슬롯은 중복 제거 전 수이며 고유 후보 수 이상, 요청 슬롯 이하다. `status`를 제공하면 raw, ok, partial, fallback_raw, fallback만 허용한다. 외부 상태는 원시 기록을 보관하고 의미가 일치할 때만 변환한다. 운영 기본 예산이 다르면 그 수치를 40으로 바꾸지 않는다. 별도 현행 비교로 보고한다.

H2에는 같은 실행의 직접 DSL, 단일 중간 표현과 변환한 DSL, 조건별 통과·탈락 대조 문서가 필요하다. `--kind H2`는 제공하지 않는다. 평가표의 ‘의미’에 생성 무효와 실행 실패를 0, 자료 부재를 미측정으로 입력한다. 두 방식이 모두 유효한 문항의 의미 보존도 따로 확인한다. 기능을 외부 검증기로 넘긴 경우 해당 조건의 DSL 자체 통과로 인정하지 않는다.

## 결과와 해석

각 비교의 `pairs.csv`가 질문별 결과다. `paired_summary.csv`는 전체와 사전 유형별 요약이다. 일반 차이는 시험에서 기준을 뺀 값이다. 모순 개선은 사라진 건수에서 새로 생긴 건수를 뺀다.

| 열 | 뜻 |
|---|---|
| hit_left, hit_right, delta | 상위 10건 안에 충분 집합 하나 이상이 전부 포함됐는지, 그 차이 |
| delta_lo, delta_hi | 확정 성공은 유지하고 미판정 문서가 있는 미완성 결과는 성공 가능성을 1까지 허용한 보수적 차이 범위. 통계적 신뢰구간과 구별한다. |
| first_left, first_right, delta_rr | 최초 완성 순위. 미완성은 빈칸이며 역순위 계산에서는 0이다. |
| pool_left, pool_right, with_recovery_* | 실제 후보에서 10개 이내 완성 가능 여부와 원문 복귀 전용까지 허용할 때의 가능성 |
| n_common_full, n_audited_full | 양쪽 모두 3개 이상 반환하고 모순 표시가 있는 질문 수와, 그중 양쪽 상위 3개의 합집합 전체를 검수한 수 |
| audited_full_removed, audited_full_added | 엄격한 공통 질문 중 모순 노출이 사라지거나 새로 생긴 질문 수. 분모가 없으면 공란이다. |
| n_extra_dense_success, n_extra_union_only | H4 어휘 후보 실패 중 Dense만으로 회복한 수, 두 단독 후보가 각각 실패하고 합집합으로만 가능한 수. 합집합은 최대 80슬롯을 쓴다. |
| n_hybrid_pool_gain, n_hybrid_pool_loss, wins, losses | 실제 40슬롯 혼합의 후보 단계 회복·퇴행과 최종 10건의 승·패 |
| common_plan_calls, n_plan_ok | H4의 실제 계획 비용과 성공한 계획 수. 모드별 실행에는 계획 호출을 재부과하지 않는다. 절대 비용을 비교할 때 공통 계획 1회를 더한다. |
| n_can_change_set, n_changed, additional_llm_calls | H5에서 검토 범위와 후보 수가 최종 깊이보다 큰 문항, 순서가 바뀐 문항, 전체 추가 호출 합 |
| median_delta_latency_ms, p95_delta_latency_ms | 각 질문별 지연 차이의 중앙값과 최근접 순위 방식의 95백분위. 10문항의 p95는 최댓값이다. |

기존 일반 평가기의 방식별 모순 비율은 독립 기술통계로만 읽는다. H5 결정은 `audited_full`을 쓴다. H5의 검증 후 비용은 누적값이므로 검증 전 값을 다시 합산하지 않는다. 원본 실행기가 남기지 않는 토큰, 실제 청구 비용과 모델 판정 타당성은 별도 확인한다. H4는 `COMPLETE.json` 및 각 모드의 계획·설정 해시를 확인한다. 해시 일치는 실제 인덱스와 모델 가중치의 동일성을 증명하지 않는다.

`pilot/fuse.py`의 RRF 동점은 이제 동가중 두 목록일 때 원본 엔진의 최고 순위·인덱스·문서 ID 순이다. 과거 오프라인 도구의 BM25 우선 규칙은 `--legacy-rrf-ties`로 재현한다. 여러 목표·다른 가중치·필터 전용 경로의 실효과는 엔진 결과로만 판정한다.
