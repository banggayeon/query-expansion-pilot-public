# 사내 모델을 사용할 수 있는 세션용 실행 지시문

자연어 검색 질문을 실행 가능한 Elasticsearch Query DSL로 만드는 방법을 비교해 줘. 합성 자료에 한정해서 실제 모델이 생성한 첫 응답, 원문 조건 보존, 검색 결과의 차이를 확인하는 일이다. 검색기나 점수 계산은 변경하지 마.

## 실행

1. `config.example.json`과 `nl2dsl`이 함께 있는 디렉터리로 이동해. `nl2dsl/protocol.md`를 읽고 `python -B -m unittest nl2dsl.test_experiment`로 확인해. 기존 v3 실험은 실행하지 마.
2. 사내에서 승인된 추가 과금 없는 DeepSeek V4.1 Flash를 먼저 사용해. Gemma 4도 같은 조건으로 사용할 수 있으면 독립 비교해. 모델별로 10문항, 문항당 최대 5회, 모델당 최대 50회다. 외부 API·유료 대체 모델·임의 재시도는 사용하지 마. 한 모델이 접근 불가하면 다른 허용 모델을 진행하고 미측정을 명시해.
3. 각 모델에 대해 `config.example.json`을 `deepseek.local.json` 또는 `gemma.local.json`으로 복사해. `endpoints.chat`의 `model`은 사내 실제 배포 ID, `url_env`는 OpenAI 호환 Chat Completions 전체 URL을 담은 환경변수 **이름**, `auth_env`는 Authorization 헤더 값을 담은 환경변수 이름으로 설정해. 필요하면 `ca_env`도 사용해. URL과 키를 코드나 결과물에 쓰지 마. 온도 0, 출력 상한 1800토큰, `extra`는 기본 빈 객체로 유지해. 사내 규격이 달라 변경이 필요하면 차이를 명시해. 생성기에는 합성 질문과 고정 스키마, 기준일, 해당 방식의 참고 조건만 전달해. ES·임베딩 연결은 필요 없어.
4. 아래 명령을 승인된 모델에만 한 번씩 실행해. 기존 결과 폴더가 있다면 완료 여부를 확인하고 같은 생성은 반복하지 마. 두 번째 명령은 이미 받은 응답을 재사용해.

```sh
python -B -m nl2dsl.experiment --generate deepseek.local.json --limit 10 --out local_ds
python -B -m nl2dsl.probes --responses local_ds/responses --out local_ds_pairs
python -B -m nl2dsl.experiment --generate gemma.local.json --limit 10 --out local_gemma
python -B -m nl2dsl.probes --responses local_gemma/responses --out local_gemma_pairs
```

## 분석과 전달

- 한 문항에서 D를 한 번 만든 후 A·B·AD·BD를 각각 독립 요청해. AD·BD는 D를 공유해. D가 불완전하면 AD·BD를 실패로 남기고 A와 B는 계속해. raw는 모델을 호출하지 않아. soft는 예비 탐색 조건이라 이번 대상에서 제외해. `--limit`을 생략하면 3문항만 실행하니 주의해.
- 모델별 `score/summary.csv`, `score/by_query.csv`, `score/pairs.csv`, 대조 폴더의 `summary.csv`와 `probes.csv`를 확인해. 원문 대비 얻고 잃은 문항, A 대 AD와 B 대 BD의 차이, 지정 오답과 빈 결과를 보고해. 생성 실패도 분모에 남겨. `invalid_D`는 조건표 실패, `rejected`는 출력 파싱·검증 실패, `query_error`는 실행 단계 오류야. 연결 실패는 측정 불가로 분리해.
- `responses`의 최초 응답과 `score/trace.jsonl`의 최종 DSL을 `nl2dsl/data/criteria.jsonl` 기준으로 대조해. 필드, 설비·부품·현상 연결, 제외 범위, 필요 이상으로 강제한 단어, 누락된 조건을 구분해. q05의 과전류와 OC, q06의 레이저 선호, q10의 한쪽 설비에만 적용되는 제외 조건을 특히 확인해.
- `responses/calls.jsonl`의 실제 호출 수, 지연, 제공된 토큰 사용량을 함께 보고해. D를 공유한 실제 비용과 각 분해 경로에서 D 한 번이 필요하다는 점을 구별해. 미제공 사용량은 미측정으로 표시해.
- 사내 경로, 모델 배포 ID, 인증 정보, 원본 로그, 원문 파일은 밖으로 내보내지 마. 결과는 내부에 저장하고 공유가 허용된 범위에서 집계와 합성 문항 번호별 오류 원인만 요약해 줘. 모델이 실제로 생성했더라도 검색 평가는 MiniIndex라는 점을 명시해. 마지막에 어떤 생성 규칙을 유지하거나 바꿀지 근거와 함께 제안해 줘.
