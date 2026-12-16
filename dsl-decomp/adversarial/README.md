# 한국어 업무 기록 검색의 반례 재생

[연구 결과](REPORT_ko.md) · [실패 원인별 색인](failures_ko.md) · [입력](cases.jsonl) · [주 결과](results.csv) · [실제 ES 교차 실험](es_transfer.csv)

저장소 루트에서 Python 3.10 이상으로 실행한다. 표준 라이브러리만 쓴다. 결과 디렉터리는 실행마다 새로 지정한다. 같은 경로를 쓰면 CSV가 덮어써진다.

## 외부 연결 없는 재생

```sh
python -B -m adversarial.experiment --out /tmp/dsl-offline
python -B -m adversarial.summary /tmp/dsl-offline
python -B -m unittest adversarial.test_experiment -v
```

73건을 실행한다. ES 전용 18건과 추가 환경 8건은 UNRUN으로 남는다. 단위 테스트는 저장한 관측의 재현 여부를 확인한다. 알려진 검색 실패가 재현되면 테스트 자체는 통과한다. 검색 동작이 바뀌면 기존 CSV를 보존한 채 새 결과와 차이를 검토한다. 인자 없는 `python -B -m adversarial.summary`는 커밋된 CSV를 집계한다.

## Elasticsearch 8.15.5 통합 실행

합성 자료 전용 로컬 일회성 노드에서만 실행한다. 아래 설정은 인증을 끄므로 루프백 바인딩을 유지한다. 실행기는 127.0.0.1의 지정 포트에서 버전을 검사하고 사례마다 고유한 `qa-dsl-<uuid>` 인덱스를 생성한다. 생성 성공 뒤 해당 인덱스만 삭제한다. 운영 인덱스와 ES_URL은 사용하지 않는다.

```sh
docker run -d --rm --name dsl-qa-8155 -p 127.0.0.1:19215:9200 \
  -e discovery.type=single-node -e xpack.security.enabled=false \
  -e xpack.ml.enabled=false -e node.store.allow_mmap=false \
  -e 'ES_JAVA_OPTS=-Xms512m -Xmx512m -XX:ActiveProcessorCount=2' elasticsearch:8.15.5
curl -fsS --retry 30 --retry-all-errors --retry-delay 2 http://127.0.0.1:19215/
python -B -m adversarial.experiment --es-port 19215 --out /tmp/dsl-es
python -B -m adversarial.summary /tmp/dsl-es
DSL_QA_ES_PORT=19215 python -B -m unittest discover -v
docker stop dsl-qa-8155
```

`--es-port`는 E군 18건과 L/H군 40건의 추가 교차 실험을 실행한다. 단일 샤드, 복제본 0, standard 분석기, title 가중치 1.6, body 1.0, 설비 keyword, 작성일 date, cosine 3차원 색인이다. 테스트는 이 환경에서 기록한 ID 순서까지 비교한다. 다른 패치 버전이나 동점 처리 차이는 우선 관측을 비교한다.

### 선택 실험

- N01–04는 동일 버전의 공식 analysis-nori를 모든 노드에 설치한 별도 로컬 테스트 클러스터에서 위 실행기에 `--nori`를 추가한다. 인덱스의 제목과 본문 분석기가 nori로 바뀐다. 사내 사용자 사전은 별도 검증한다.
- M01–04는 사내에서 승인된 무료 Gemma 4 엔드포인트가 있을 때만 `--gemma-config config.json`을 추가한다. 루트 README의 GEMMA_CHAT_URL과 필요 시 인증·CA 설정을 따른다. config.json의 chat 연결과 모델을 사용하며 필드 설명은 합성 자료용 config.example.json 기준이다. 합성 질문별 계획을 한 번씩 생성하고 ES BM25로 비교한다. 출력에는 생성 계획이 포함된다. 연결·계획 검증 오류는 실험을 중단하며 품질 실패로 합산하지 않는다. 기본 실행과 단위 테스트는 모델을 호출하지 않는다.

## 입력과 판정

- JSONL 한 줄이 실험 조건 하나다. 같은 질문으로 연산자·예산 등을 바꾼 행도 있다. 문서 ID는 행 안에서만 유효하다. `docs`는 ID별 문서 또는 본문, `sets`는 충분한 근거의 대안 목록이다. 내부 배열은 전부 필요하다. `conflicts`는 명시한 오답이며 미확인은 별도다. `hypothesis`, `expected`, `allowed`에 가설과 허용 의미를 기록했다.
- A는 입력 인자 검사다. L/H/E는 상위 K 안에서 충분 집합 하나 이상을 확보하고 지정 오답이 없어야 성공한다. V는 검토 후 첫 문서를 판정한다. 특정 DSL과의 문자열 비교는 없다. 정답은 계획 생성이나 검색 요청에 전달하지 않는다.
- CSV의 `raw`는 baseline=raw일 때 원문 검색, before일 때 검토 직전 목록이다. `hits`는 실험 후 목록, delta는 엄격 성공의 차이다. A의 거부 결과는 빈 배열이다. `observed`에는 대조 계획, 경로, 인용 판정 등 관측값이 들어간다. `cause`는 설계한 가설에 따른 분류이며 성공 행에서는 대조 조건을 나타낼 수 있다.
- 고정 입력을 바꿀 때만 각 모듈의 cases()를 수정하고 실행기에 `--generate`를 붙여 저장소의 cases.jsonl을 다시 만든다. 평상시에는 JSONL을 직접 재생한다.
