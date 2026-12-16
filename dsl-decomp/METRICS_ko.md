# 통제 비교 결과 읽기

각 모드의 `attribution_summary.csv`에서 `group=__ALL__`을 먼저 본다. `n`은 질문 수이고 지표는 해당 질문 **건수**다. `attribution.csv`는 질문·방식별 0/1 판정이다. 두 파일 모두 비교 기준은 같은 모드, 같은 질문의 원문 검색(`raw`)이다. 기본 평가표의 `--baseline` 설정과 독립적이다. 빈칸은 적용할 수 없거나 판단 자료가 없다는 뜻이다.

## 원문과 비교하기

| 열 | 집계 기준 |
|---|---|
| raw_hit, hit | 원문 또는 해당 방식의 최종 상위 k에 충분한 근거 집합 하나 이상이 온전히 포함됨 |
| gain, loss | 원문 실패 → 성공, 원문 성공 → 실패. 두 값의 차이가 hit 변화량 |
| raw_pool_hit, pool_hit, pool_gain, pool_loss | 최종 절단 전 실제 후보 전체에서 같은 비교 |
| candidate_miss, budget_miss, ranking_miss | 후보에 완전한 집합이 없음, 완전한 집합이 모두 k보다 큼, k 안에 넣을 수 있었지만 순위에서 밀림. hit와 세 누락 건수의 합은 n |
| empty, raw_empty | 최종 결과가 없음. 생성 실패도 전체 분모에 유지 |
| plan_failed, route_error, partial | 계획 실패, 경로 오류, partial 상태. 한 질문이 여러 열에 해당할 수 있음 |
| labeled | 정답 파일에 conflicts를 제공한 질문 수. 빈 배열도 포함 |
| raw_conflict, conflict | 상위 k에 지정 오답이 하나라도 있음. 빈 결과는 노출 0건으로 센다. 별도 기본 평가표는 상위 3개 이내에서 비어 있지 않은 결과만 비교 |
| conflict_added, conflict_removed, conflict_to_empty | 원문 대비 오답 노출이 생김, 사라짐, 사라진 경우 중 결과가 비어 있음 |
| raw_strict, strict, strict_gain, strict_loss | 근거를 확보하면서 지정 오답이 없는 경우의 성공과 변화. 빈 결과는 실패 |

오답·엄격 성공 지표의 분모는 `labeled`다. 지정 오답이 없더라도 미판정 문서가 있을 수 있다.

## Dense가 어떤 근거를 보탰는지 확인하기

하이브리드 실행에서 **실제로 배분한 후보 수**로 비교한다. 예산이 40이면 통상 BM25 20개와 Dense 20개다. BM25 단독 실행의 40개와 구분한다. 단독 모드에서도 `lex_pool_hit`과 `lex_top_hit`은 기록한다.

| 열 | 집계 기준 |
|---|---|
| dense_used, dense_labeled | Dense 결과를 실제 결합한 질문 수와 그중 오답 표시가 있는 질문 수 |
| lex_pool_hit, dense_pool_hit, union_pool_hit | 어휘 후보, Dense 후보, 양쪽 합집합에 각각 충분한 근거가 있음 |
| lex_top_hit, dense_top_hit | 두 목록 각각의 원래 상위 k에 충분한 근거가 있음 |
| union_only | 각 후보 목록이 단독으로는 실패하고 합집합에서만 충분한 근거가 모임. 최종 순위에서 다시 밀릴 수 있음 |
| dense_rescue | 어휘 후보 전체에는 충분한 근거가 없고 결합 후 상위 k에는 있음. 양쪽 근거가 함께 필요한 경우도 포함 |
| fusion_gain, fusion_loss | 어휘 상위 k 대비 결합 상위 k의 근거 확보 개선·퇴행. 기존 어휘 후보의 순위 상승만으로도 개선 가능 |
| fusion_new_conflict, dense_only_conflict | 결합 상위 k에 새로 등장한 지정 오답이 어휘 상위 k에 없었음, 또는 어휘 후보 전체에도 없었음 |

Dense 관련 지표의 분모는 `dense_used`, 오답 관련 두 지표의 분모는 `dense_labeled`다. 어휘 요청이 모두 실패해 Dense 결과를 사용하지 않은 경우는 이 분모에서 빠지며 전체 hit에는 실패로 남는다.

## 최종 순위에서 사라진 목적 찾기

`route_contributions.csv`에서 `bm25:0`은 원문, `bm25:1`부터는 생성한 목적 순서, `dense:0`은 공통 Dense 경로다. `returned`는 해당 경로의 반환 수, `selected`는 그중 최종 상위 k에 남은 수, `selected_support`는 그중 정답의 근거 ID에 해당하는 수다. `final_ranks`는 1부터 시작한다. `missing_at_k=1`이면 해당 경로의 문서가 하나도 남지 않았다. `error`로 경로 오류를 구분한다. 계획 생성에 실패하면 해당 방식의 경로 행은 없다.

`reused=1`은 `physical_route` 결과를 공유했다는 뜻이다. 여러 경로가 같은 문서를 찾을 수 있어 경로별 수치를 합산하면 중복된다. 경로에 문서가 속했다는 사실만으로 목적의 의미 충족이나 해당 경로의 인과적 효과를 판단할 수 없다.
