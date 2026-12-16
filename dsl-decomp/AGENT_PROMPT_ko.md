# 사내 에이전트 실행 지시문 · v3

목표는 현재 내부 Gemma 4와 ES를 사용해, 원문 질의에서 찾던 근거가 DSL 변환 후 사라지거나 새로 발견되는 이유를 3~5문항에서 확인하는 것이다. 계획 작성에 그치지 말고 아래 순서대로 가능한 단계까지 실행해 줘. 정답·권한·연결이 없으면 가능한 검증을 먼저 마치고 미실행 사유를 기록해 줘.

## 1. 연결 전 확인

- `V3_ko.md`, `README.md` 연결 설정, `PILOT_ko.md` 입력 형식을 확인해. 먼저 `V3_ko.md`의 오프라인 재현을 진행해. 이미 완료된 출력 폴더는 보존해.
- 기존 인증·조회 코드에서 BM25·Dense 호출, 매핑과 분석기, 날짜 필드의 실제 의미, 임베딩 모델·차원·prefix, 모델 API, 원문 ID와 청크 매핑을 확인해. 운영 코드·인덱스를 변경하지 말고 읽기 전용 경로와 별도의 로컬 어댑터를 사용해.
- 승인된 내부 서비스만 사용해. 외부 API와 유료 모델 호출, 데이터와 설정의 외부 전송, 실측 파일의 Git 업로드는 하지 마. 사용자 권한 필터가 필요하면 인증된 서버의 필터를 `V3_ko.md`의 run_internal에 전달해. CLI 제한을 풀거나 질문 파일에서 권한을 받지 마.
- 연결이 허용되면 `python -B -m gemma_es check --mode bm25` 또는 hybrid로 매핑을 확인해. 접근 권한이 필요한 경로는 서버에서 같은 확인을 해. 이전 실행에서 연동이 확인됐다면 불필요한 모델 smoke 호출은 반복하지 마.

## 2. 질문과 조건을 먼저 고정

승인된 질문 중 3~5건만 정해. 가능하면 식별자·약어, 필수와 선호가 섞인 조건, 부정의 적용 범위, 두 대상의 독립 비교, 날짜 의미가 다른 사례를 포함해. 예를 들어 아래와 같은 유형이야.

- 장비 코드 뒤에 붙은 약어를 임의로 시간 표현으로 확장하는가?
- ‘야간 우선’이라는 선호가 주간 기록을 제외하는 필터로 변하는가?
- ‘리셋 외 조치로 해결’에서 리셋 실패 후 다른 조치로 해결한 문서를 남기는가?
- ‘지난달 작성된 A의 점검과 B의 교환’에서 두 목적에 공통 기간을 유지하는가?
- 사건 발생일과 문서 작성일을 구분하는가?

입력은 qid·query만 담은 `local_questions.jsonl`로 만들어. 정답은 검토된 충분 근거 집합과 확인된 지정 오답을 별도 `local_gold.jsonl`에 보관해. 문서 ID는 실제 검색 결과와 같은 단위로 맞춰. gold가 없는 경우 짐작한 문서를 정답으로 삼지 마. 연쇄 검색이 필요한 질문은 지원 한계로 따로 기록해.

`examples/conditions.jsonl`을 참고해 검색 전에 질문별 필수·선호·제외, 적용 대상, 경계 사례를 `local_conditions.jsonl`에 적어. 조건표를 생성 모델에 보내지 마. 질의와 DSL의 로컬 저장이 허용되지 않으면 아래 `--audit-plans`를 빼고 의미 검수는 미측정으로 남겨.

## 3. 한 번 실행하고 방식별로 비교

아래는 사용자별 필터가 필요 없는 승인 환경에서 쓸 예시야. 실제 스냅샷 식별자와 고정 기준일, gold 해시를 채워 실행해. gold가 없으면 `--gold-sha256`을 생략해. Dense를 사용할 수 없으면 `--mode bm25`로 실행해. hybrid 한 번이면 BM25도 출력돼. 운영 복구와 본문 검증을 이번 비교에 섞지 마.

```sh
python -B -c "from pilot.run_contract import file_hash; print(file_hash('local_gold.jsonl'))"
python -B run_pilot.py --input local_questions.jsonl --config config.json --as-of YYYY-MM-DD --controlled --mode hybrid --pool-k 40 --k 10 --snapshot VERSION_TAG --gold-sha256 GOLD_HASH --audit-plans --out local_live
python -B -m pilot.report local_live --pool-k 40 --k 10
```

한 문항에서 원문은 생성 0회, direct·single·planned는 각 1회야. 통제 실험의 생성 요청은 질문 3~5건에 총 9~15회로 제한해. 중단된 결과는 채점하지 마. 기존 v2 실행 결과가 있으면 보존해. 새 기록이 없던 원 실행에 재생성한 계획을 소급해 붙이지 마.

## 4. 조건 검수와 채점

질문별 조건표와 검수용 기록이 있으면 검색 점수를 보기 전에 아래 준비 명령으로 검수지를 생성해. 사람이 `worksheet.txt`를 보고 `ratings.csv`에 판정과 근거를 입력한 뒤에만 score를 실행해. 사람이 아직 검토하지 않았다면 검수 대기라고 표시하고 가능한 기계적 채점은 계속 진행해. 검수자에게는 방식 대응표를 보여주지 마.

```sh
python -B -m pilot.meaning prepare local_conditions.jsonl local_live/bm25/diagnostics.jsonl --out local_review_live
python -B -m pilot.meaning score local_review_live --out local_meaning_live
```

검토된 gold가 있을 때만 다음 명령으로 채점해.

```sh
python -B -m pilot.report local_live --gold local_gold.jsonl --pool-k 40 --k 10 --out local_report_live
```

## 5. 보고

`local_findings.md`에 합성과 실측을 구분해 아래를 정리해. 원문·내부 주소·설비 식별자·토큰을 외부로 보내지 마.

1. 실행 여부와 중단 사유, 질문 수, 방식별 생성 실패, 검색 오류, 빈 결과와 부분 성공을 구분해. 명령과 공유를 뺀 호출 수도 기록해.
2. BM25부터 raw 대비 근거 손실·신규 확보와 지정 오답, direct 대 single, single 대 planned의 승패를 적어. 분해한 목적 수와 최종 k에 남은 경로를 확인해.
3. Hybrid에서는 공통 Dense 보완, 합집합으로만 가능한 근거, Dense 결합 후 새로 들어온 지정 오답을 구분해. `METRICS_ko.md`의 분모를 따라.
4. 실패 사례별로 조건 오해, 어휘 후보 누락, 예산·순위 손실, 공통 Dense 보완, 판단 불가를 구분해. 근거가 없는 원인은 미확인으로 남겨. 승자 선정과 운영 반영은 보류해.
