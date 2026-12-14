# Gemma 4로 한국어 업무 기록 검색하기

자연어 질문에서 검색 조건과 키워드를 **Gemma 한 번으로** 추출한다. Python이 허용된 조건만 Elasticsearch 8.15 DSL로 바꾸고, 키워드 검색과 원문 기반 벡터 검색을 병렬 실행한다. 두 검색의 순위를 합쳐 **검토할 후보**를 반환한다.

**사용 범위**는 이미 본문과 문서 벡터가 색인된 환경이다. 문서 적재, 인덱스 변경, 후보별 사실 검증, 다문서 추론이나 최종 답변 생성은 포함하지 않는다. 실제 서버와 데이터에 연결해 본 결과는 없다. 모든 예시는 합성 데이터다.

## 1. 먼저 오프라인에서 확인하기

Python 3.10 이상이면 된다. 추가 설치는 없다. 압축을 푼 뒤 `gemma_es_lab` 폴더에서 실행한다. 윈도우에서 출력 인코딩이 맞지 않으면 `python -X utf8 -B`로 실행한다.

```bash
python -B -m gemma_es demo
python -B -m gemma_es demo --debug
python -B -m unittest discover -s tests -v
```

데모는 고정된 가짜 응답으로 동작한다. 테스트 중 HTTP 관련 항목은 로컬 127.0.0.1의 임시 포트만 쓴다. 실제 호출 없이 처리 단계를 보려면 아래 세 파일을 순서대로 읽으면 된다.

| 파일 | 확인할 부분 |
|---|---|
| [예상 Gemma 응답](examples/plan.json) | 원문 근거 `span`과 조건 사이의 `where` 관계 |
| [실제 코드가 만든 DSL](examples/preview.json) | `bm25:0`의 `bool.filter`와 `dense:0`의 `knn.filter`가 같은지 |
| [합성 검색 결과](examples/demo_output.json) | `ranks`에 원문 및 재작성 검색의 순위가 어떻게 표시되는지 |

예시 질문은 “2026년 11월 작성된 EQ-17 기록 중 리셋 이외의 조치로 온도 알람을 해결한 사례”다.

- `c1`은 작성일이다. 한국 시각 11월 1일 0시 이상, 12월 1일 0시 미만으로 제한한다.
- `c2`는 설비 ID다. 예시에서는 `equipment_id`가 정확한 키워드 필드라고 가정한다.
- `c3`과 `c4`는 알람과 복구 조치의 관계다. 본문을 읽어야 한다. 리셋 시도가 실패한 뒤 다른 조치로 복구한 문서 A를 보존하기 위해 리셋을 `must_not`으로 제외하지 않는다.
- A는 조건에 맞고 B는 리셋으로 복구해 맞지 않는다. C는 복구 근거가 부족하다. 셋 모두 후보에 있을 수 있다. 모의 순위는 합산 동작 설명용이다.

## 2. 실행 환경에 맞추기

`config.example.json`을 `config.json`으로 복사한다. Bash에서는 `cp config.example.json config.json`, PowerShell에서는 `Copy-Item config.example.json config.json`을 쓰면 된다. **예시의 모델명, 차원, 필드와 설비 ID 패턴은 가정값이다.**

| 설정 | 무엇을 맞추나 |
|---|---|
| `index` | 읽을 수 있는 단일 인덱스 또는 별칭. 소문자 영문·숫자로 시작하고 점, 밑줄, 하이픈을 허용한다. |
| `text_fields` | 검색용 본문 필드와 가중치. 제목이 없으면 제목을 지운다. 기본 BM25 유사도를 쓰는 `text`가 적합하다. 별도 similarity 설정 시 그 점수를 따른다. |
| `source_fields` | 후보에 돌려줄 원본 필드만 선택한다. `field.keyword`가 다중 필드라면 원본 `field`를 지정한다. |
| `fields` | 조건용 별칭과 실제 경로. `keyword`에는 `eq`, `date`에는 기간 연산만 지원한다. 예시의 `equipment`와 `written`은 논리 이름이다. 실제 경로에 `.keyword`를 자동으로 덧붙이지 않는다. |
| `fields.*.pattern` | 식별자 전체가 일치해야 하는 정규식. 사용할 ID 형식에 맞게 바꾸거나 필요 없으면 항목을 지운다. |
| `fields.*.prefilter` | 필드 의미, 값 표기, 채움률이 확실할 때만 true로 켠다. 불확실하면 false로 시작한다. 없는 필드는 설정에서 지운다. 정형 필드가 아예 없으면 `"fields": {}`로 둔다. |
| `vector_field`, `vector_dims` | 검색 가능한 float `dense_vector` 경로와 실제 차원. 예시 1024를 그대로 가정하지 않는다. 루트 또는 일반 object 하위 필드를 지원한다. nested 벡터와 별도 벡터 DB는 어댑터가 필요하다. |
| `endpoints.chat.model` | Gemma 4 서버가 받는 정확한 모델명. |
| `endpoints.embedding.model`, `query_prefix` | 색인된 벡터와 짝을 이루는 질의 인코더와 질의 지시문. 차원만 같아서는 부족하다. 기존 임베딩 함수가 접두어를 붙인다면 빈 문자열로 둔다. |
| `window`, `num_candidates`, `top_k` | 경로당 받아올 수, kNN 샤드당 탐색 후보 수, 합친 후 반환 수. 기본값은 50, 200, 10이다. 성능 측정 전의 시작값이다. |
| `base_filters`, `require_user_filters` | 서버가 관리하는 공통 필터와 사용자별 필터 필수 여부. 아래 권한 항목을 확인한다. |

**기본 HTTP 어댑터**는 OpenAI 호환 요청과 응답 모양을 가정한다. 연결할 서버 주소는 기본값이 없으며 직접 지정한 곳으로만 보낸다. 외부 제공자나 자동 대체 경로는 없다. 허가된 주소와 인증정보만 사용한다. HTTPS를 권장한다. 예시의 `.invalid` 주소는 실제 서버가 아니다.

```bash
export GEMMA_CHAT_URL='https://gemma.example.invalid/v1/chat/completions'
export EMBED_URL='https://embedding.example.invalid/v1/embeddings'
export ES_URL='https://es.example.invalid'
```

PowerShell의 환경변수 지정 예시는 `$env:ES_URL = 'https://es.example.invalid'`이다. URL 앞뒤에 인용부호가 실제 값으로 들어가지 않도록 한다.

- 채팅과 임베딩은 전체 요청 URL을 넣는다. ES는 인덱스와 `/_search`를 제외한 기본 URL이다.
- `GEMMA_AUTH`, `EMBED_AUTH`, `ES_AUTH`에 필요한 경우에만 `Authorization` 헤더 값 전체를 설정한다. 예를 들어 `Bearer <토큰>` 또는 `ApiKey <인코딩된 키>`가 들어간다. 실제 토큰은 비밀 관리 도구로 관리한다. 코드와 셸 기록에 남기지 않는다.
- 별도 CA 인증서가 필요하면 `GEMMA_CA_BUNDLE`, `EMBED_CA_BUNDLE`, `ES_CA_BUNDLE`에 각각 PEM 파일 경로를 지정한다. 기본 클라이언트는 리다이렉트와 시스템 프록시 환경변수를 따르지 않는다.
- 채팅 요청은 `messages`, `temperature=0`, `max_tokens=1800`, `stream=false`를 쓴다. 서버가 지원하는 경우에만 `endpoints.chat.extra`에 `{"response_format":{"type":"json_object"}}` 등의 옵션을 넣는다. 시스템 메시지를 받지 않는 서버는 아래 어댑터에서 서버의 채팅 템플릿으로 변환한다.
- 임베딩 요청은 `{"model":"…","input":"문장"}`이고 응답의 `data[0].embedding`을 읽는다. 채팅은 `choices[0].message.content`를 읽는다. API 형태가 다르면 [transport.py](gemma_es/transport.py) 또는 아래 어댑터만 바꾼다.

## 3. 작은 단위로 실서버 연결하기

아래 명령의 질문은 가상 예시다. 민감한 질의는 명령행 인자에 남지 않도록 `-q`를 생략하고 표준 입력에 한 줄로 넣을 수 있다. 저장한 계획과 디버그 출력에는 질문이나 필드 경로, 권한 조건, 문서 본문이 포함될 수 있으므로 외부에 전달하지 않는다.

```bash
# 네트워크 호출 없이 실제 시스템 프롬프트와 사용자 입력의 내용을 확인
python -B -m gemma_es prompt -q "EQ-17의 과열 또는 EQ-22의 누수 기록"

# ES 매핑만 읽는다. 임베딩 모델과 필드 의미까지 검증해 주지는 않는다.
python -B -m gemma_es check

# Gemma 한 번만 호출해 계획을 저장
python -B -m gemma_es plan -q "EQ-17의 과열 또는 EQ-22의 누수 기록" > plan.json

# 바로 위와 같은 질문으로 저장한 계획을 DSL로 변환. 네트워크 호출 없음
python -B -m gemma_es preview --plan-file plan.json -q "EQ-17의 과열 또는 EQ-22의 누수 기록"

# 계획을 재사용한다. 임베딩과 ES만 호출
python -B -m gemma_es search --plan-file plan.json -q "EQ-17의 과열 또는 EQ-22의 누수 기록"

# 새 질문을 한 번에 실행
python -B -m gemma_es search --debug -q "EQ-17을 제외하고 지난달 발생한 진동 문제 찾아줘"
```

- `plan.json`은 UTF-8로 저장한다. Windows PowerShell 5.1의 출력 리디렉션이 UTF-16이면 `python -X utf8 -B -m gemma_es plan -q "질문" | Set-Content -Encoding utf8 plan.json`으로 저장한다.
- 상대 날짜를 포함한 계획은 생성과 검색에 같은 `--as-of 2026-12-14`처럼 기준일을 지정한다. 기본은 실행 당일 한국 시각이다. 같은 질문에만 계획을 재사용한다.
- `check --mode bm25`는 벡터 필드 검사를 건너뛴다. `check`에는 매핑 조회 권한이 있어야 한다. 검색에는 매핑 조회를 강제하지 않는다.
- `preview`는 `--plan-file` 또는 `--raw`가 없으면 Gemma를 한 번 호출한다. 출력의 `<embedding>`은 자리 표시자다. `search`가 실제 벡터로 채운다.
- 틀린 JSON, 허용되지 않은 필드, 근거가 없는 ID, 잘린 응답, 벡터 오류, 부분 실패는 중단된다. 자동 재시도나 임의의 원문 검색 전환은 없다. 원문 실행은 `--raw`로 명시한다.

## 4. 기존 에이전트에 붙이기

일반 호출은 다음처럼 한다. `user_filters`를 만들 수 있는 주체는 인증된 백엔드다. 에이전트 도구에 노출할 사용자 인자는 질의 문자열 하나면 충분하다.

```python
from gemma_es import SearchEngine, load_config

cfg = load_config("config.json")
engine = SearchEngine(cfg)

def retrieve(query: str, trusted_user_filters: list[dict]):
    response = engine.search(query.strip(), user_filters=trusted_user_filters)
    return {
        "candidates": response["hits"],
        "plan": response["plan"],
        "needs_review": response["deferred_atom_ids"],
        "warnings": response["warnings"],
    }
```

이미 SDK로 세 서비스에 접근한다면 아래처럼 함수를 주입한다. `custom_chat`, `custom_embed`, `custom_search`는 기존 함수명으로 바꾼다. 실제 ES 호출에는 요청 본문 전체를 전달한다. 경로별 호출이 동시에 일어나므로 클라이언트가 동시 사용을 지원해야 한다.

```python
class Intranet:
    def chat(self, system, user):
        return custom_chat(system=system, user=user)  # JSON 문자열
    def embed(self, text):
        return list(map(float, custom_embed(text)))  # 실수 리스트
    def search(self, body):
        return custom_search(index=cfg["index"], body=body)  # ES 응답 dict

engine = SearchEngine(cfg, clients=Intranet())
```

**권한 유지** — 예시 설정은 단일 사용자 데모이므로 `base_filters=[]`, `require_user_filters=false`다. 실제 문서 접근 제어는 ES 권한·기존 백엔드의 정책을 유지한다. 애플리케이션이 개별 사용자 권한을 적용한다면 `require_user_filters=true`로 바꾸고, 인증 정보로 계산한 `user_filters`를 매번 주입한다. 누락 시 모델 호출 전에 중단한다. CLI는 사용자별 필터를 주입하지 않으므로 이 설정에서 `search`와 `preview`는 차단된다. 제공된 필터의 권한상 적절성은 서버가 보장해야 한다. LLM으로부터 직접 DSL, 인덱스, 권한이나 API 주소를 받지 않는다.

## 5. 검색 방식과 비교 실험

| 실행 | Gemma | 임베딩 | ES 검색 |
|---|---|---|---|
| `search --raw --mode bm25` | 0 | 0 | 1 |
| `search --raw --mode dense` | 0 | 1 | 1 |
| `search --raw` | 0 | 1 | 2 |
| `search --mode bm25` | 1 | 0 | 1 |
| `search --mode dense` | 1 | 1~2 | 1~2 |
| `search` | 1 | 1~2 | 2~3 |

`--plan-file`을 쓰면 계획된 검색에서도 Gemma 호출이 0회다. `use_rewrite=false`로 재작성 벡터 경로를 끄면 원문 벡터 한 번만 계산한다. `--raw`에도 공통·사용자 권한 필터는 그대로 적용한다.

- **계획** — [프롬프트](gemma_es/prompts/gemma4_prompt_ko.txt)와 [검증기](gemma_es/planner.py)가 명제, 원문 구간, 논리 트리, 키워드와 재작성 문장을 다룬다. JSON 검증은 구조와 일부 원문 근거만 검사한다. 모델이 원문 조건을 누락하거나 잘못된 관계를 만들 수 있다.
- **필터** — [변환기](gemma_es/dsl.py)가 `all`에서 확정된 제약만 남긴다. `any`의 한쪽이 무제한이면 전체 OR의 필터를 보류한다. `not` 안에 미확정 조건이 있어도 해당 부정을 필터로 만들지 않는다. `unresolved`가 있으면 모델의 모든 필터를 보류한다. `filter_atom_ids`는 필터 구성에 사용한 ID다. OR에서는 각 문서가 이 ID를 전부 만족한다는 뜻이 아니다. 누락된 필드는 `must_not term`을 통과할 수 있다.
- **BM25** — 키워드 최대 3묶음을 한 요청의 `multi_match`로 검색한다. 구문 일치와 설비·증상 조합은 가산점으로 활용한다. 메타데이터만으로 성립하는 OR 대안이 있으면 그 대안도 후보에 포함한다. 순수 필터 쿼리에는 별도 최신순 정렬이 없다.
- **벡터** — `POST /{index}/_search`의 최상위 `knn.filter`에 공통 제약을 적용한다. 원문은 보존하고 비어 있지 않은 다른 재작성문이 있을 때만 두 번째 벡터를 추가한다.
- **순위** — [가중 RRF](gemma_es/fusion.py)는 같은 `(_index, _id)`를 합친다. 각 방식에서 가장 좋은 순위 한 개만 골라 `가중치 / (rrf_k + 순위)`를 더한다. BM25와 벡터 원점수의 단위 차이를 피하고 재작성 횟수에 따른 중복 가산을 줄인다. `rrf_score`는 정답 확률이 아니다.

처음에는 정답 문서를 아는 질문을 짧은 용어 검색, 명시적 조건, OR·제외·선후 관계로 나눠서 다음 순서로 비교한다.

1. `--raw --mode bm25`와 `--raw --mode dense`로 기존 두 검색의 차이를 확인한다. `--raw`로 원문 결합을 측정한다.
2. 같은 질문에서 `use_rewrite=false`로 한 번 저장한 계획을 적용한다. 정답이 사라지면 `filter_atom_ids`와 ES 필드 누락 여부를 먼저 확인한다.
3. 같은 계획에 `use_rewrite=true`만 바꿔 재작성 벡터의 추가 이득을 본다. 질문별 정답 문서 Recall@10, 필수 근거가 전부 들어온 질문 비율, p95 지연, JSON 실패율을 따로 본다. 정답이 한 건이면 Hit@10과 같다.

## 설계에 참고한 공개 코드

아래 아이디어를 참고해 독립 구현했다. 원본 프레임워크 설치는 필요 없다.

- [OrLog 프롬프트](https://github.com/informagi/OrLog/blob/f8c29aa374cd728b9c3c1ba7ebfdc553fc91c68c/configs/Problog/prompts.json)에서 원자 명제와 논리 구조를 동시에 받는 방식을 참고했다. 여기서는 ID 기반 JSON 트리를 쓴다.
- [LangChain ElasticsearchTranslator](https://github.com/langchain-ai/langchain-community/blob/f425a3ed1933173fb3694b81359d1519c4f82d36/libs/community/langchain_community/query_constructors/elasticsearch.py)에서 연산과 필드를 코드로 순회하는 구조를 참고했다.
- [Onyx 검색어 프롬프트](https://github.com/onyx-dot-app/onyx/blob/0908d842168ecc37e3d52115bab6441b2ac171d9/backend/onyx/prompts/search_prompts.py)와 [검색 도구](https://github.com/onyx-dot-app/onyx/blob/0908d842168ecc37e3d52115bab6441b2ac171d9/backend/onyx/tools/tool_implementations/search/search_tool.py)에서 검색용 키워드와 자연어를 구분하는 방식을 참고했다. 여기서는 한 번의 계획 응답에 두 출력을 합쳤다.
- Elasticsearch 8.15.0 버전의 [kNN 검색](https://github.com/elastic/elasticsearch/blob/v8.15.0/docs/reference/search/search-your-data/knn-search.asciidoc), [bool](https://github.com/elastic/elasticsearch/blob/v8.15.0/docs/reference/query-dsl/bool-query.asciidoc), [range](https://github.com/elastic/elasticsearch/blob/v8.15.0/docs/reference/query-dsl/range-query.asciidoc) 문서를 기준으로 요청 구조를 작성했다.
