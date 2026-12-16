# 한국어 자연어 질의에서 Elasticsearch Query DSL 생성하기

**연구 목표는 검색에 효과적인 DSL을 자동으로 생성하는 것이다.** 검색 엔진과 검색 정책을 고정하고 생성 방법에 따른 실제 근거 확보와 손실을 비교한다.

[개념별 표기 확장 · 사내 실행 및 전후 비교](CONCEPTS_ko.md) — 등록한 표기·약어를 같은 개념 안에서만 OR로 묶는다. 기본값은 꺼짐이며 기존 Nori 설정을 유지한다.

[연구 목표와 다음 실험](RESEARCH_GOALS_ko.md) · [에이전트 작업 지침](AGENTS.md)

[자연어 → DSL 예비 실험과 결과](nl2dsl/README.md) · [Codex Cloud 후속 검증](nl2dsl/CODEX_ko.md) · [사내 모델 실행 지시문](nl2dsl/INTERNAL_ko.md)

아래는 기존 Gemma 4 기반 v3 파일럿의 실행 및 재현 자료다. 앞으로 검증할 생성 방식과 현재 구현의 차이는 연구 목표 문서에서 확인할 수 있다.

## v3 통제 실험

[Codex Cloud ES 재현 지시문](CODEX_ES_REPLAY_ko.md) · [v2 반례 실험](adversarial/REPORT_ko.md) · [v2 아키텍처 검토](architecture_review/REVIEW_ko.md)

[사내 에이전트 지시문](AGENT_PROMPT_ko.md) · [실행과 채점](V3_ko.md) · [지표 읽기](METRICS_ko.md) · [조건 검수](MEANING_ko.md) · [조건 강도와 목적 분리 실험](FACTORIAL_ko.md)

다음 두 명령으로 합성 질문 3개를 실행하고 비교 보고서를 만든다. 매번 새 경로를 지정한다.

```sh
python -B run_pilot.py --demo --controlled --mode hybrid --out local_run
python -B -m pilot.report local_run --gold examples/pilot_gold.jsonl --out local_report
```

`local_report/REPORT.md`에서 원문 대비 근거 손실, 지정 오답과 Dense 보완을 확인한다. 검수용 어휘 절을 로컬에 저장하려면 실행 전에 [검수 안내](MEANING_ko.md)를 참고한다. 기본 설정은 저장하지 않는다.

[직접 생성과 통합 경로](DIRECT_ko.md), [별도 가설 평가](EVAL_ko.md), 아래 v2 기록은 이전 실험을 재현할 때 참고한다. v3 진입점은 위 명령이며 별도 패치가 필요 없다.

이미 색인된 문서에서 검색 후보를 찾는 Python 3.10+ 프로토타입이다. 추가 설치 없이 표준 라이브러리만 사용한다. 기본 검색은 Gemma가 한 번 생성한 조건을 검증해 목적별 어휘 검색과 벡터 검색을 실행한다. [설계 비교 및 검증 결과](DESIGN_ko.md)에서 선택 이유와 한계를 확인할 수 있다.

## v2 통합 실험

**처음에는 [실행 및 판단 가이드](PILOT_ko.md)를 읽고 `python -B run_pilot.py --demo --verify --out demo_out`으로 시작한다.** 검색과 채점이 연결된 예시는 `examples/replay`에 있다. `python -B -m unittest discover`로 전체 테스트를 돌린다.

이하의 일반 검색 명령은 경로별 window를 사용한다. 동일한 총 요청량 비교는 run_pilot.py에서만 적용한다. 기존 설계서의 결과는 최초 버전의 기록이다. v2는 원문 후보에만 의존한 경우 partial, 과도한 제외·필드 제약 가능성은 warnings로 표시한다. `search --verify`는 검색 후 허용된 텍스트를 모델에 추가 전송한다. 기본은 꺼져 있다. 검토 전 후보는 hits, 판정 내역은 check, 검토 후 순서는 checked_hits다. [검토 규칙](VERIFY_ko.md)을 참고한다.

## 1. 연결 없이 먼저 실행

`run_pilot.py`가 있는 폴더에서 실행한다. Windows에서 `python` 명령이 없다면 설치된 Python 3.10 이상의 `py -3`를 사용한다.

```shell
python -X utf8 -B -m gemma_es demo
python -X utf8 -B -m gemma_es demo --case compare
python -X utf8 -B -m gemma_es demo --case negation --debug
python -X utf8 -B -m unittest discover -s tests -v
```

첫 데모의 주 후보는 N1과 N2다. 비교 데모의 첫 두 후보는 V1과 H1이다. 데모는 합성 문서 14건에 고정 계획과 3차원 벡터를 적용한다. 외부 모델과 ES를 호출하지 않는다. 테스트는 로컬 루프백 서버도 사용한다.

## 2. 연결 설정

`config.example.json`을 `config.json`으로 복사한다.

```shell
python -c "from pathlib import Path; Path('config.json').open('xb').write(Path('config.example.json').read_bytes())"
```

| 항목 | 환경에 맞게 변경할 값 |
|---|---|
| `endpoints.chat.model` | 배포된 Gemma 4의 실제 요청 모델명 |
| `index` | 읽기 권한이 있는 단일 인덱스 또는 별칭 |
| `text_fields` | 검색할 text 필드명과 가중치. 본문 하나만 쓰면 `{"content":1.0}` |
| `source_fields` | 실제 문서에서 반환할 필드의 경로. 벡터는 제외한다 |
| `fields` | 필터용 keyword, date의 실제 path와 설명. 설비 ID 정규식도 수정한다. 필터가 없으면 `{}` |
| `vector_field`, `vector_dims` | 색인된 float dense_vector의 경로와 차원. BM25 단독이면 예시값을 유지해도 된다 |
| `endpoints.embedding.model`, `query_prefix` | 색인과 호환되는 임베딩 모델 및 그 모델의 질의 전처리 규칙 |
| `max_goals`, `top_k`, `window`, `num_candidates` | 기본 3, 10, 50, 200. 최종 문서 수는 목적 수 이상 권장 |

예를 들어 본문이 `content`, 설비 키가 `asset.keyword`이고 원문에서 `asset`을 읽는다면 text_fields와 source_fields를 각각 수정하고 `fields.equipment.path`를 `asset.keyword`로 지정한다. 논리 필드 이름 `equipment`는 유지할 수 있다. 작성일과 사건 발생일을 구분해 설명에 적는다. nested 전용 검색, 중첩 벡터, 바이너리 벡터는 지원하지 않는다.

### PowerShell 예시

```powershell
$env:GEMMA_CHAT_URL = "https://chat.example.invalid/v1/chat/completions"
$env:ES_URL = "https://es.example.invalid:9200"
$env:EMBED_URL = "https://embed.example.invalid/v1/embeddings"
```

### Bash 예시

```bash
export GEMMA_CHAT_URL="https://chat.example.invalid/v1/chat/completions"
export ES_URL="https://es.example.invalid:9200"
export EMBED_URL="https://embed.example.invalid/v1/embeddings"
```

`.invalid`는 자리표시자다. 채팅과 임베딩은 OpenAI 호환 엔드포인트의 전체 경로, ES는 인덱스와 `/_search`를 뺀 기본 URL로 입력한다. 지정한 서버로만 요청한다. 기본 클라이언트는 리다이렉트와 프록시 환경변수를 따르지 않는다.

- 인증이 필요하면 승인된 비밀 관리 경로로 `GEMMA_AUTH`, `EMBED_AUTH`, `ES_AUTH` 각각에 Authorization 헤더 값 전체를 주입한다. 형식은 `Bearer <token>` 또는 `ApiKey <encoded-key>`다. 실제 값은 설정 파일이나 명령 기록에 남기지 않는다.
- 별도 신뢰 인증서가 필요하면 `GEMMA_CA_BUNDLE`, `EMBED_CA_BUNDLE`, `ES_CA_BUNDLE`에 PEM 파일 경로를 설정한다. 기본은 시스템 인증서를 검증한다.
- Chat은 `messages`, `max_tokens`, `temperature=0`, `stream=false`를 전송한다. 서버가 지원하면 `endpoints.chat.extra`에 `{"response_format":{"type":"json_object"}}`를 추가할 수 있다. 모델이 JSON 밖에 해설을 붙이면 계획 검증에 실패한다. 추가 추론 출력 제어가 필요하면 해당 서버가 지원하는 옵션을 사용한다.
- 기본 HTTP 응답 대기 설정은 30초, ES의 검색 timeout은 5초다. `timeout_seconds`와 `search_timeout_ms`로 변경한다. 전체 요청의 절대 시간 상한과는 다르다.

## 3. 실제 연결은 아래 순서로 확인

| 명령 | 호출 대상 | 확인할 내용 |
|---|---|---|
| `python -X utf8 -B -m gemma_es trial --debug` | Gemma 3회 | 합성 질문, 예시 필드만 전송. JSON 형식과 일부 필수 조건 검사 |
| `python -X utf8 -B -m gemma_es check --mode bm25` | ES 매핑 | 본문·메타데이터 경로와 타입 |
| `python -X utf8 -B -m gemma_es check` | ES 매핑 | 벡터 타입, 색인 여부 및 차원까지 확인 |
| `python -X utf8 -B -m gemma_es preview -q "EQ-17 온도 알람"` | Gemma 1회 | 실제 필드로 생성한 DSL과 임베딩 입력. ES 검색 없음 |
| `python -X utf8 -B -m gemma_es probe -q "EQ-17 온도 알람"` | 매핑 및 실제 검색 | 연결 상태와 경로별 건수·시간만 출력. 본문 출력 없음 |
| `python -X utf8 -B -m gemma_es search` | 실제 검색 | 입력 한 줄을 받아 계획과 문서 후보 출력 |

임베딩이 준비되지 않았다면 `probe`나 `search`에도 `--mode bm25`를 쓴다. 매핑 조회 권한이 없다면 관리자가 확인해 준 경로로 `preview` 후 `search`를 사용할 수 있다. `trial`은 예시 필드에 대한 진단이므로 실사용 필드의 정확도는 `preview`에서 별도로 확인한다. 실제 검색은 문서·매핑·인덱스를 변경하지 않는다.

### 같은 질문으로 검색 전략 비교

```shell
python -X utf8 -B -m gemma_es search --raw -q "EQ-17 펌프 진동과 EQ-28 모터 과열 사례를 각각 찾아줘"
python -X utf8 -B -m gemma_es search --single -q "EQ-17 펌프 진동과 EQ-28 모터 과열 사례를 각각 찾아줘"
python -X utf8 -B -m gemma_es search -q "EQ-17 펌프 진동과 EQ-28 모터 과열 사례를 각각 찾아줘"
```

각각 원문 검색, 단일 목적 B, 선택적 분해 B+C다. `--single`은 모델 입력과 검증 모두 한 목적으로 제한한다. 무검증 DSL 실행 경로는 제공하지 않는다.

### 모델 출력 저장 후 재실행

```shell
python -X utf8 -B -m gemma_es plan --as-of 2026-12-15 -q "지난달 작성된 EQ-17 온도 알람" --out plan.local.json
python -X utf8 -B -m gemma_es preview --as-of 2026-12-15 -q "지난달 작성된 EQ-17 온도 알람" --plan-file plan.local.json
python -X utf8 -B -m gemma_es search --as-of 2026-12-15 -q "지난달 작성된 EQ-17 온도 알람" --plan-file plan.local.json
```

`--plan-file`은 계획을 다시 검증하고 계획 생성 호출을 생략한다. 별도 --verify를 켜면 본문 검토 호출은 수행한다. `--out`은 새 파일만 생성한다. 원문과 기준일은 저장할 때와 동일하게 준다. 실제 질의는 셸 이력 노출을 피하도록 `-q`를 생략하고 표준 입력을 이용할 수 있다. 계획, 검색 결과와 `--debug` 출력에는 질의·문서·경로·접근 조건이 포함될 수 있다.

## 4. 결과 읽기

- `hits`는 최종 후보이며 `candidate_only=true`다. `verify`에 남은 사실이나 시간 선후 관계는 아직 판정하지 않았다. `goals[].top`은 목적별 순위이고 `selected`는 최종 후보에 남은 개수다.
- `recovery_hits`에는 원문 검색 결과가 있다. 서버 권한은 유지하지만 Gemma가 해석한 날짜·설비·제외 조건은 적용하지 않는다. 주 후보와 무조건 합치지 않는다. `--raw`를 명시하면 원문 결과가 `hits`에 온다.
- `bm25:0`과 `dense:0`은 원문이다. 번호 1부터는 `g1`, `g2`, `g3`에 대응한다. `route_counts`는 반환된 후보 개수다. `durations_ms`는 경로별 대기 시간을 포함한 실측치이며 병렬 실행 때문에 합이 전체 시간과 다를 수 있다.
- `ok`는 검색이 완료됐다는 뜻이다. `partial`은 일부 실패, 미해결 조건, 빈 목적 또는 최종 선택 누락이다. `fallback`은 모델 계획 생성 실패로 `hits`를 비우고 원문 후보만 보존한다. `issues`와 `plan.unresolved`를 확인한다.
- 종료 코드 2는 설정·권한·실행 오류, 3은 결과 JSON에 `issues`가 있는 경우다. 0이어도 검색 결과가 비거나 `unresolved`가 있을 수 있다. `probe.connections_ok`는 질의의 정답 여부를 나타내지 않는다.

## 5. 기존 Python 서비스에 연결

```python
from gemma_es import SearchEngine, load_config

cfg = load_config("config.json")
engine = SearchEngine(cfg)
result = engine.search("EQ-17 온도 알람", mode="hybrid")
for hit in result["hits"]:
    print(hit["_id"])
```

기본 설정은 단일 사용자 데모용이다. ES 자체 접근 통제를 유지한다. 애플리케이션이 사용자별 권한을 적용하는 환경에서는 `require_user_filters=true`로 바꾸고 인증된 서버에서 만든 ES 필터 배열을 매번 `engine.search(query, user_filters=filters)`와 `preview`에 전달한다. 필터가 없으면 요청 전에 중단한다. CLI는 동적인 사용자 권한을 주입하지 않는다. 접근 조건은 사용자 질의나 모델 출력에서 가져오지 않는다.

이미 SDK가 있다면 아래 세 메서드를 가진 어댑터를 주입한다. 내부 함수명과 입출력만 연결하고 병렬 호출이 가능한 클라이언트를 사용한다.

```python
class Adapter:
    def chat(self, system, user):
        return chat_client.complete(system=system, user=user)  # JSON 문자열

    def embed(self, text):
        return [float(x) for x in embedding_client.encode(text)]

    def search(self, body):
        return dict(es_client.search(index=cfg["index"], body=body))

engine = SearchEngine(cfg, clients=Adapter())
```

SDK에서 인증·권한 실패는 `PermissionError`, 일시적인 외부 서비스 실패는 `RuntimeError`로 전달한다. 위 예시의 클라이언트 객체는 사용 환경에서 주입한다. `check`와 `probe`를 자체 구동할 때에는 매핑 조회도 연결한다.
