# Codex Cloud · 생성한 DSL의 실제 검색 효과 검증

`dsl-decomp` 최신 main에서 새 브랜치를 만들어. 먼저 `AGENTS.md`, `RESEARCH_GOALS_ko.md`, `nl2dsl/protocol.md`, `nl2dsl/README.md`를 읽어. 기존 PR의 검색 경로 실험을 이어가지 마.

목적은 한국어 질의에서 생성할 DSL의 필수 조건 강도를 결정하는 거야. 이미 고정한 A·B·AD·BD·soft와 원문을 실제 ES에 걸었을 때 주제어 강제 때문에 근거를 놓치는지, 완화하면 다른 부품이나 현상이 섞이는지 확인해. 핵심 비교는 A 대 soft, A 대 AD, B 대 BD야. 모델 재호출, 외부 유료 API, 운영망·사내망 접근, 검색기 튜닝, RRF·Dense·요청 분리는 하지 마.

## 재생과 비교

1. `python -B -m unittest nl2dsl.test_experiment adversarial.test_verify_nl2dsl`을 실행해. 데이터·정답·출력·프롬프트와 후보 10개, 최종 3개를 고정하고 질의당 DSL은 한 개만 사용해. 기존 MiniIndex 비교는 `nl2dsl/results`에 있어.
2. 허용된 환경에서 로컬 합성 전용 Elasticsearch 8.15.5 일회성 노드를 사용해. 루프백에만 바인딩하고 클러스터 이름을 `v3-synthetic-only`로 설정해. `adversarial/README.md`의 노드 기동 예를 참고할 때 Docker에는 `-e cluster.name=v3-synthetic-only`도 추가해. 별도 영구 서버를 구축하지 마. 이번에 만든 임시 자원만 정리해.
3. 아래 두 명령을 먼저 실행해. Nori가 있으면 각각 `--nori`를 추가해 새 경로에서 반복해. 분석기와 버전, 설치 출처를 명시하고 사용 불가능한 조건은 미측정으로 남겨. 준비 문제에 매달리지 마.

```sh
python -B -m adversarial.verify_nl2dsl --es-port 19215 --out local_standard
python -B -m adversarial.verify_nl2dsl --es-port 19215 --probes --out local_standard_pairs
```

4. ES가 실행되지 않아도 생성기 검토를 끝내. `nl2dsl/data/criteria.jsonl`의 28개 조건을 기준으로 A·B·AD·BD·soft가 만든 최종 DSL을 원문과 대응시켜. 검색 결과와 무관하게 보존·누락·과제약·표현 한계·불확실을 구별해. 문서·정답을 보고 DSL을 고쳐 기존 점수를 덮어쓰지 마.
5. 실행한 각 환경에서 원문 대비 상위 3건에 새로 얻은 질문과 잃은 질문, 지정 오답, 빈 결과, 동점 범위와 대조 문서 양성 유지·오답 유입·정확 통과를 함께 제시해. q03·q05·q06·q09·q10은 필드, 토큰, 논리 범위가 어떻게 작용했는지 원문과 검색 절로 설명해. 표면어 일치와 ‘관찰되지 않음’ 또는 ‘0건’ 같은 서술의 의미를 구별해. 같은 설비의 다른 부품이 1위가 된 문항도 확인해.
6. 설비·부품·현상의 각 묶음을 필수로 유지하고 동일 개념 내부에서만 표기 변형을 허용할 가치가 있는지 판단해. 일괄 완화, 분해 상시 적용, 현재 직접 DSL 유지 중 어떤 선택이 실제 결과로 지지되는지와 다음에 필요한 최소 검증을 적어.

`nl2dsl/es_review/` 아래 한국어 보고서, 질문별 결과 CSV, 조건 검수표, 재현 명령을 남기고 PR을 만들어 줘. 실제 측정과 정적 검토를 구분하고 테스트 통과를 품질 근거로 사용하지 마. 노드 파일·캐시·모델 응답 추가본·내부 설정은 커밋하지 말고 병합은 하지 마.
