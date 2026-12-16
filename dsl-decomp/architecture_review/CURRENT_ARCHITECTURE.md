# 현재 구조와 동작

기준은 `87121fbd70bfe6ccd88b33aa64040c140c65a47a`의 추적 파일 49개다. 경로와 줄 번호는 이 커밋 기준이다. [검토 결과](REVIEW_ko.md)에서 실험에 주는 영향을 설명한다.

## 1. 호출 경계

`gemma_es/__init__.py`의 공개 API는 `SearchEngine`, `load_config`, `PlanError`다. Python 표준 라이브러리만 사용한다. 서버나 색인 파이프라인 없이 이미 색인된 기록에서 문서 후보를 고른다. 증거 사이의 인과관계 판정이나 답변 생성은 범위 밖이다.

```text
gemma_es/__main__.py ──┬─ check / probe → mapping.check_mapping
                       ├─ demo / trial → demo → tests.mini_index + examples
                       └─ plan / preview / search → SearchEngine ──┐
run_pilot.py → run_arm → PilotEngine(SearchEngine) + _Meter ─────┤
                                                                 ↓
   planner.messages → clients.chat → parse_response → dsl.resolve
   config → dsl.access_filters ───────────────┐        ↓
                               dsl.requests_for ← 목적별 ES 절
                                  ├─ bm25 ──────────────────────┐
                                  └─ dense → embed → fill_vector│
                                                               ↓
                       clients.search → fusion._hits → fuse → engine._merge
CLI / run_arm → 선택적 verify.verify_candidates → clients.chat → 순서 조정
run_arm → runs.jsonl + diagnostics.jsonl     pilot/fuse.py → 별도 순위 JSONL
                 runs.jsonl + gold.jsonl → pilot/evaluate.py → CSV
```

도식은 일반적인 계획 경로다. 일반 검색은 원문 요청을 먼저 발행한다. 실험은 계획을 먼저 만든다. `run_pilot`은 `pilot.evaluate.records/valid_id`를 가져오고 채점기는 엔진을 가져오지 않는다. 위 두 진입점 모두 검토를 엔진 밖에서 호출한다.

| 위치 | 책임과 직접 의존성 | 변경 시 확인할 점 |
|---|---|---|
| [config.py](../gemma_es/config.py) 20–73, [설정 예](../config.example.json) | 필드·형식·한도·가중치 검증, 파일 로드 | BM25만 써도 벡터 설정과 두 가중치가 필수다. endpoint 확인은 지연된다. |
| [planner.py](../gemma_es/planner.py) 25–119, [프롬프트](../gemma_es/prompts/gemma4_prompt_ko.txt) | KST 달력, 공개 필드 투영, 질문·JSON 파싱, 원문 근거 검사 | 입력은 query, today_kst, fields, text_fields, max_goals다. 물리 메타 경로·권한은 숨긴다. |
| [dsl.py](../gemma_es/dsl.py) 12–169 | config와 planner 사용. 권한 합성, IR 검증과 ES 절 생성, 검색 본문·벡터 조립 | 날짜·ID 규칙과 ES 구문이 Resolver에 함께 있다. 요청 조립은 별도 함수다. |
| [engine.py](../gemma_es/engine.py) 93–238 | 위 모듈, transport, fusion에 직접 의존. 실행·재사용·오류 수집·원문 병합·진단 | `_pipeline`이 미리보기, 실행 순서, 실패 정책, 결과 형식을 함께 정한다. IR 전용 경고도 이 파일에 있다. |
| [fusion.py](../gemma_es/fusion.py) 7–68, engine 14–47 | ES 응답 검사, 검색 계열별 가중 RRF, 무점수 처리, 목적 교차 선택 | 경로 이름과 ES hit 구조를 직접 읽는다. 검색 계열 추가 시 양쪽을 확인해야 한다. |
| [verify.py](../gemma_es/verify.py) 21–129 | planner의 파서, transport의 권한 예외, 주입한 chat 사용. 허용 텍스트 추출, 판정·인용 검사, 모순 후보 후순위 이동 | 계획 순서로 g1…을 복원한다. 원본 hit 참조를 공유하며 접근권한을 재검사하지 않는다. |
| [transport.py](../gemma_es/transport.py) 18–166, [mapping.py](../gemma_es/mapping.py) 4–82 | 동기 HTTP, 환경변수·TLS, Chat/Embedding 응답 해석, ES 요청. 매핑은 별칭 뒤 각 인덱스를 검사 | `check/probe`에서만 매핑을 미리 확인한다. `version()`은 자동 호출하지 않는다. |
| [CLI](../gemma_es/__main__.py) 21–111, [demo.py](../gemma_es/demo.py) 15–93 | 명령 분기·출력·종료 코드. Offline은 고정 계획과 벡터 사용 | demo와 trial은 tests 및 examples에 의존한다. trial은 실제 chat을 쓰고 scope만 모의 실행한다. |
| [run_pilot.py](../run_pilot.py) 19–132, 160–223 | 계획 우선 실행, 균등 배정, 비용 계측, 검토 전후 행, 파일 관리 | 비공개 `_fetch` 재정의, 동적 `slots`, 생성 뒤 `clients` 교체에 의존한다. |
| [evaluate.py](../pilot/evaluate.py) 44–161, [fuse.py](../pilot/fuse.py) 25–53 | 최소 충분 집합 채점과 요약, 별도 점수 파일의 두 목록 융합 | ID만으로 채점한다. fuse는 엔진과 동점 규칙이 다르다. |

## 2. 실제 인터페이스와 자료구조

- `SearchEngine(cfg, clients=None)`는 검증한 설정을 깊은 복사한다. 기본 `Clients` 또는 `chat(system, user) -> str`, `embed(text) -> list[float]`, `search(body) -> dict`를 가진 동시 호출 가능한 객체를 받는다. 점검에는 `mapping() -> dict`도 필요하다. Chat은 OpenAI 호환 첫 choice를 기대한다. 기본 temperature 0, max_tokens 1800이며 `extra`로 두 값 모두 바꿀 수 있다. Gemma 전용 동작은 프롬프트와 모델 배포 설정에 집중된다.
- `plan(query, *, as_of=None) -> dict`는 모델 JSON을 검증하고 **원래 IR**을 돌려준다. `preview/search(query, *, as_of, mode, user_filters, plan, raw)`의 키워드는 선택값이다. `search`만 debug를 받는다. preview도 계획이 없고 raw가 꺼져 있으면 chat을 호출한다. plan과 raw의 동시 지정은 거부한다.
- IR은 `{goals:[{need:str, scope:node|{}, rank:node|{}, verify:list[str]}], unresolved:list[str]}`다. 질문 4,000자, 모델 출력 32,000자, 목적 1~3개, 목적별 scope와 rank 합계 32노드, 깊이 0~5, 절별 12개다. 중복 키·비표준 상수를 거부하며 단일 코드 블록을 허용한다. `resolve`는 논리 경로를 ES 경로로 바꿔 `{id, need, scope:dict|None, rank:dict|None, verify}` 목록을 만든다. ID와 날짜의 원문 경계를 검사하고 날짜를 KST 반개구간 등으로 변환한다. need와 rank의 의미 충실성까지 검사하지는 않는다.
- `requests_for`는 `(requests, embedding_inputs)` 두 사전을 만든다. 키는 `bm25:N` 또는 `dense:N`이다. 0은 원문, 1 이상은 목적 번호다. ACL은 base와 사용자 필터의 합이다. BM25는 바깥 `bool.filter`에 ACL과 scope, `must`에 rank를 적용한다. Dense는 `knn.filter.bool.filter`에 같은 ACL과 scope를 넣고 `query_prefix + need`를 임베딩한다. rank 안의 must나 제외는 Dense에 적용되지 않는다. 원문은 ACL만 공유한다.
- 물리 요청은 본문 템플릿과 임베딩 입력이 모두 같은 최초 경로다. 별칭은 같은 Future를 참조한다. `route_counts`는 논리 경로별 정상 반환 수다. 재사용을 제외하지 않고 더하면 중복된다. `requests`의 벡터는 디버그 시에도 자리표시자다.
- 결과는 `candidate_only, mode, as_of, plan, warnings, issues, reused_routes, verification, has_unresolved, status, durations_ms, route_counts, goals, hits, recovery_hits`를 포함한다. 목적별 hit는 `(_index, _id, _source, goals[gN]={rrf_score,ranks})` 형태다. 원문 hit에는 ranks와 rrf_score가 바로 붙는다. 목적 요약에는 own_state/count/top, baseline_only, state, selected, verify_required가 있다.
- RRF는 같은 문서의 각 계열 최고 순위에 대해 `weight / (rrf_k + rank)`를 한 번 더한다. 동점은 최고 순위, 인덱스, ID 순이다. 목적 Dense가 있고 어휘 경로가 필터 전용이거나 전부 0점이면 어휘 단독 문서를 뒤에 보충한다. 목적별 순위를 한 행씩 교차하고 같은 문서는 소속만 추가한다. 한 목적이고 scope가 없을 때만 원문을 주 순위에 섞는다.

**결합도와 테스트 경계**. Gemma 모델명과 통신 방식은 주입으로 교체하기 쉽다. 다만 planner와 verify가 같은 chat을 사용하며 프롬프트와 IR 수용 규칙은 함께 변경해야 한다. ES 의존성은 DSL 생성부터 hit와 문서 ID, 융합까지 이어진다. ES 버전이나 검색 엔진 교체에는 HTTP 어댑터 외에도 이 계약들의 회귀 검사가 필요하다. `tests/test_dsl.py`와 `test_fusion.py`는 서비스 없이 순수 규칙을 검증하고 `test_http_cli.py`는 직렬화와 요청 경계를 확인한다. `tests/test_pilot.py`와 `pilot/test_evaluate.py`가 각각 슬롯과 채점을 다루지만 실험 명세 전체의 일치는 별도 검사가 필요하다.

## 3. 진입점별 의미

| 상황 | 일반 search | run_arm / 평가 |
|---|---|---|
| 시작 | 질문 및 ACL 확인, 외부 저장 계획은 먼저 검증. 원문과 온라인 계획 병행, 작업자 4개 | 질문·ACL 확인 후 계획 확정, preview로 물리 예산 산정, search에 같은 IR 전달 |
| 깊이 | 각 경로 window, 최종 top_k | top_k를 pool로 설정, 물리 경로별 size와 knn.k 제한, 마지막에 k 절단 |
| 계획 실패 | 온라인 실패는 fallback, hits 비움, recovery_hits 유지. 잘못된 저장 계획은 예외 | fallback_raw로 원문을 재배정해 평가. 계획 실패 유형은 diagnostics에 저장 |
| 경로 오류 | 성공 경로 보존, issues와 partial. 모두 실패하면 예외. 권한 예외는 전체 중단 | 중단 시 파일 일부가 남을 수 있다. 정상 결과 중 fallback_raw가 partial을 가릴 수 있다. |
| 검토 | hits와 checked_hits 병기. check 문제는 issues에 추가 | planned와 planned_checked가 같은 후보를 공유하고 비용은 각각 누적치다. 검토는 단일·원문에 적용하지 않는다. |

`verify_candidates`는 문서×목적별 checks에 대해 허용 문자열 합계 3,000자 이하만 보낸다. 기본 5쌍씩 2회다. 판정이 supported/contradicted면 제공한 필드에 연속 인용이 있어야 한다. 모든 소속 목적에서 각각 모순이 확인된 문서만 안정적으로 뒤로 이동한다. 배치 호출·파싱 실패는 전체 순서를 보존한다. 예산 소진과 필드 누락은 해당 쌍을 미확인으로 두고 다른 유효 판정은 반영할 수 있다.

`run_arm`은 `(rows, trace)`를 반환한다. qid와 system별 candidates는 순위 선택에 쓰인 고유 `_index/_id` 목록이고 ranked는 최종 부분집합이다. recovery_only는 진단 전용이다. 채점기는 대체 가능한 충분 집합 중 하나가 전부 있으면 hit, 최대로 충족한 비율을 coverage로 둔다. 실패는 후보 누락, 확보한 최소 집합이 k 초과, 순위 탈락으로 나눈다. 검수한 비어 있지 않은 결과의 상위 min(3,k)에서 충돌을 센다. 무답 문항과 부모 문서 ID 변환은 별도 작업이다.

## 4. 문서 대조

| 근거 | 관찰과 해석 |
|---|---|
| README 9, 103–107 ↔ engine 198–229, run_pilot 74–127 | 원문에만 의존하면 partial이라는 문구는 own_count=0에 한정된다. 자체 후보가 있어도 최종 k에는 원문만 남을 수 있다. 파일럿의 selected 판정 기준은 pool이다. |
| README 105 ↔ engine 115–122, 179–185 | 경로 시간은 작업자가 시작한 뒤의 임베딩·통신·검사 시간이다. 제출 후 큐 대기는 빠지고 실패 시 경로 시간도 없다. 재사용 시간도 복제된다. |
| PILOT_ko 66 ↔ dsl 63–69, 144–149 및 engine 139–146 | ‘같은 검색’은 구조 동등성이다. 기본 boost 표기만 달라도 재사용되지 않는다. |
| PILOT_ko 58–69 ↔ run_pilot 84–103, 188–200 | 일반 검색과 파일럿의 복귀 차이는 문서화된 정책이다. 데모는 single을 거부하고 planned는 1개 목적도 허용한다. 표의 분해 효과에는 다른 계획과 경로 배분 효과도 포함된다. |
| 프롬프트 10 ↔ dsl 90–100 | should의 최소 수를 항상 쓰라고 하지만 다른 필수 절이 없으면 생략해도 1을 채운다. 생성 규칙이 수용 규칙보다 엄격하다. |
| VERIFY_ko 29–32 ↔ verify 95–128 | 호출 실패와 예산 소진을 구별해야 한다. reviewed는 형식 검토 완료다. 실제 compare 판정 9건 모두 unknown이어도 reviewed다. |
| DESIGN_ko 1, 84–92 및 pilot/README 5, 78–79 | 60개 테스트는 초기 기록이다. 통합판은 99개다. Python 3.9 언급은 독립 채점기 범위다. 점수 파일 RRF와 엔진 RRF는 별도 알고리즘이다. pilot/experiment_ko의 A~F도 이 검토의 A/B/C와 다른 실험명이다. |
