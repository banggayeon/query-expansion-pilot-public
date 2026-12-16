# Direct DSL Generator 연동 가이드

대상은 생성기 담당자, 검색 엔진 담당자, 평가 담당자다. 이 문서의 API는 제안이다. 기존 공개 API와 CLI에는 Direct 실행 기능이 없다. [계약 예제](contract_example.py)는 저장 응답을 모의 색인에서만 재생한다. 모델을 호출하거나 생성기를 구현하지 않는다.

## 1. 팀 사이의 경계

**생성기 담당자**는 한국어 질문과 공개 필드만 받고 ES Query DSL 절 하나를 JSON 문자열로 돌려준다. 생성기가 ES를 호출하거나 인덱스·권한·예산을 지정할 수 없게 한다. 1차 계약은 단일 목적 BM25다. 생성기 함수의 두 번째 인자에는 호스트가 호출 수와 시간 한도를 적용한 chat 함수만 주입한다. 이미 생성된 응답을 읽는 실행은 별도 system으로 기록한다.

```python
from dataclasses import dataclass
from datetime import date
from typing import Callable, Protocol

@dataclass(frozen=True)
class DirectInput:
    query: str
    as_of: date                       # KST 기준일
    text_fields: tuple[str, ...]      # 승인된 검색 필드만

class DirectGenerator(Protocol):
    def generate(self, request: DirectInput,
                 chat: Callable[[str, str], str]) -> str: ...
```

예제에서 허용하는 응답은 아래와 같다.

```json
{"match":{"body":{"query":"온도 알람","operator":"and"}}}
```

`{"query":...}` 전체 본문까지 반환하는 기존 개발물이 있다면 생성기 경계에서 키가 정확히 `{"query"}`인지 검사한 경우에만 내부 절을 꺼내도록 별도 계약 버전을 둔다. 나머지 키를 무시하는 처리는 피한다. 모델 응답을 dict로 먼저 변환하면 중복 JSON 키를 잃으므로 가능한 한 원문 문자열로 받는다.

**검색 엔진 담당자**는 서버에서 ACL을 확정하고 호출 전 입력과 한도를 확인한다. `accept_direct`의 최소 허용 목록은 match 하나, 승인 필드 하나, 1~180자 query, 명시적 and/or다. 결과를 새 사전으로 재구성한다. 다음은 호스트가 추후 사용할 연결 예다. 아래 `prepare_direct`는 제안 함수이며 import 대상은 저장소에 있다.

```python
from architecture_review.contract_example import (
    DirectGenerator, DirectInput, accept_direct,
)
from gemma_es.config import validate_config
from gemma_es.dsl import access_filters, requests_for
from gemma_es.planner import check_query
from run_pilot import allocate

def prepare_direct(cfg, query, ref, user_filters, pool, k,
                   generator: DirectGenerator, metered_chat):
    validate_config(cfg)
    check_query(query)
    if not cfg["require_user_filters"]:
        raise PermissionError("사용자별 권한이 필요한 실행입니다.")
    acl = access_filters(cfg, user_filters)  # 인증 서버가 구성한 값
    if not (type(pool) is int and type(k) is int and 1 <= k <= pool <= cfg["window"]):
        raise ValueError("후보 예산 오류")
    request = DirectInput(query, ref, tuple(cfg["text_fields"]))
    goal = accept_direct(request, generator.generate(request, metered_chat))
    bodies, inputs = requests_for(cfg, acl, "bm25", 1, goal["need"],
                                  goal["scope"], goal["rank"])
    preview = {"requests": bodies, "reused_routes": {}}
    sizes = allocate(preview, pool)
    for name, body in bodies.items():
        body["size"] = sizes[name]
    return goal, bodies, inputs, sizes
```

단일 BM25 전용이라 대표 경로가 하나다. 생성기에서 바로 `clients.search`를 호출하지 않는다. `prepare_direct`는 서버가 신뢰하는 코드 안에서만 쓴다. Protocol은 타입 계약일 뿐 프로세스 격리를 제공하지 않는다. 생성기 자체는 검토한 내부 코드여야 한다.

### 표현 범위를 넓힐 때

- 첫 단계가 단일 match만 허용하므로 날짜·설비·구문·복합 조건까지 비교하려면 검증기를 먼저 확장해야 한다. 단순 예제의 hit로 A와 B의 성능을 판단하지 않는다.
- `dsl.Resolver`는 IR을 받는다. ES 절을 그대로 넘기면 구조가 다르다. A의 검증기는 별도로 JSON을 재귀 순회하고, 허용된 bool, match, match_phrase, multi_match, term, range의 키·필드·값·연산·타입만 재구성한다. 깊이 5, 목적당 32노드, 절별 12개, 명시적 혼합 should 최소 수, slop 0~10, boost 0.1~5 등 B의 상한과 맞춘다. 날짜·식별자는 공개된 논리·물리 필드 대응표와 원문 근거를 대조하고 KST 경계가 맞는지 확인한다. 확인할 수 없으면 거부한다. `size/from/sort/aggs/script/knn/_source` 등과 미지원 연산은 어느 깊이에서도 허용하지 않는다.
- 단일 ES 절은 BM25의 바깥 must 안에 통째로 넣는다. 임의의 bool을 평탄화하면 should 기본 동작이 바뀔 수 있다. **단일 절에서 필수 제약을 안전하게 분리할 수 없으므로 이 계약으로 Dense를 실행하거나 원문을 병합하지 않는다.**
- hybrid를 추가하려면 별도 버전에서 `{need, scope, rank, verify}`를 받고 scope와 rank는 각각 **ES 절**로 검증한다. B의 IR로 변환할 필요가 없다. 공통 scope를 두 경로에 똑같이 적용한다. 필수 조건이 rank에만 남지 않는지 표본 검수한다. 두 생성기에 같은 외부 scope를 공급하는 실험은 조건 해석을 고정한 별도 실험이다.

## 2. 내부 스키마

아래는 공통 실행 함수에 들어가기 직전과 실행 후의 제안 타입이다. `dict`는 이미 검증·재구성한 ES 절 또는 서버가 만든 본문만 의미한다. 외부 요청에서 아래 타입을 직접 역직렬화해 신뢰하지 않는다.

```python
from typing import Literal, TypedDict

class Goal(TypedDict):
    id: str                           # g1, g2, ... 호스트가 부여
    need: str
    scope: dict | None
    rank: dict | None
    verify: list[str]

class Plan(TypedDict):
    version: int
    generator: Literal["raw", "ir", "direct"]
    goal_policy: Literal["one", "adaptive", "fixed"]
    goals: list[Goal]                 # raw는 빈 목록
    unresolved: list[str]
    warnings: list[dict]

class Route(TypedDict):
    name: str                         # bm25:1 등
    physical: str                     # 최초 대표 경로
    role: Literal["primary", "recovery", "merged"]
    body: dict
    embedding_input: str | None
    slots: int                        # 별칭은 0, 대표가 비용 소유

class RunRow(TypedDict):
    qid: str
    system: str
    candidates: list[str]
    ranked: list[str]
    status: Literal["raw", "ok", "partial", "fallback_raw", "fallback"]
    check_status: Literal["not_run", "reviewed", "incomplete"]
    requested_slots: int
    returned_slots: int
    searches: int
    llm_calls: int
    embedding_calls: int

class Outcome(TypedDict):
    row: RunRow
    plan_state: Literal["na", "valid", "invalid", "unavailable"]
    route_state: dict[str, str]       # success / empty / error / skipped
    issues: dict[str, str]            # 단계와 비민감 오류 코드
    reused: dict[str, str]
    origin: dict[str, list[str]]      # 문서 ID → 논리 경로들
    selected_at_k: dict[str, int]
    own_selected_at_k: dict[str, int]
    checks: dict[str, int]            # 대상, 실행, 판정별 수
    unresolved: bool
    metrics: dict[str, float]         # 단계 ms, 바이트, 토큰 등 확보한 값
```

`Plan`은 서버 내부 객체다. B/C의 `goals`에는 `resolve(cfg, query, ir, ref)` 결과를 그대로 쓴다. A의 `g1`은 `need=query, scope=None, rank=승인된 절, verify=[]`다. 단일 A에서도 내부 키는 `bm25:1`이다. `direct:1`은 `fusion.py:43–46`에서 거부된다. 전략명은 `system`으로 구별한다. 입력 IR과 원본 Direct 응답은 서로 다른 형식으로 보관하며 `--plan-file`은 기존처럼 IR 전용으로 둔다.

`RunRow`는 기존 채점기에 제출하는 최소 공통 행이다. 실시간 행에는 `latency_ms`를 추가하고 확보된 경우 `input_tokens`도 추가한다. 측정하지 않은 값은 생략한다. `Outcome`은 별도 진단이다. `origin`은 융합 전 각 경로의 문서 ID로 만든다. `selected_at_k`는 최종 k에 남은 목적 소속 수, `own_selected_at_k`는 그중 목적 자체 경로에도 나온 수다. 물리 요청을 원문과 공유한 경우 reused를 별도로 표시한다. 출처 일치는 인과적인 증분 효과를 의미하지 않는다.

## 3. 실행 규칙

1. 인증 서버가 사용자 범위를 검증하고 `access_filters`로 base와 합친다. 모델, 입력 파일, 저장된 계획에서 ACL을 받지 않는다. `config.validate_filters`의 한 키 확인만으로 사용자를 인증할 수 없다. 권한이 없는 사용자를 빈 필터로 표현하지 않는다. 승인된 정책에서 거절한다.
2. 모든 전략에 같은 `1 ≤ k ≤ pool ≤ window < num_candidates`를 적용한다. 생성 전 mode, 허용 목적 수, 모델 호출 상한을 확인한다. 원문 없는 실험은 경로 번호 1부터, 명시적 원문은 0부터 만든다. `requests_for`가 인덱스 외의 요청 옵션과 바깥 ACL을 소유한다. 실제 인덱스는 transport가 지정한다.
3. 동일 요청의 대표 경로를 확정한 뒤 `allocate`를 한 번 적용한다. pool이 대표 수보다 작으면 실행 조건 오류다. 예컨대 40슬롯, 원문 없는 두 목적 hybrid는 네 경로에 10씩이다. 원문 포함 여섯 경로는 7,7,7,7,6,6이다. 순서와 나머지 배분 규칙을 고정하고 목적 순서에 대한 민감도를 별도 확인한다. 대표의 size와 knn.k를 함께 변경한다. 재사용 응답은 경로마다 참조하되 과금은 대표에만 한다. 짧은 응답이나 실패의 슬롯을 다시 쓰지 않는다.
4. 물리 검색마다 실제 시도·반환 수를 남긴다. 생성에 실패해 검색을 배정하지 않았다면 요청·반환 슬롯을 모두 0으로 두고 명세의 pool 상한과 구분한다. 정상 행은 고유 후보 수 ≤ 정상 반환 합계 ≤ 배정 합계 ≤ pool을 만족해야 한다. 각 응답에서 timeout, 조기 종료, shard 실패, hit 형식과 개수 초과를 검사한다. 임베딩 실패로 발행하지 않은 ES는 검색 횟수 0이다. 권한·정책·예산을 거친 결과만 융합한다.
5. 원문 복구 전용 경로는 candidates에서 제외한다. `_index/_id`를 고유 키로 쓰고 청크 사용 시 사전에 고정한 부모 매핑과 중복 제거 순서를 전 시스템과 gold에 적용한다. 후보를 고정하고 검토 전후 각각 k에서 절단한다. `verify_candidates`를 재사용하려면 `plan.goals`에 순서대로 need와 verify를 제공하고 hit의 goals 키를 맞춘다. 검토할 조건이 없는 A의 check_status는 not_run이다.

| 사건 | 공통 처리와 기록 |
|---|---|
| ACL 누락, 401/403, PermissionError, AccessDenied | 다른 예외보다 먼저 처리한다. 일부 결과·원문 복귀·검토를 금지하고 해당 실행을 무효화한다. 이미 발행한 요청의 회수는 보장할 수 없다. |
| 생성 JSON/절 거부 또는 생성 시간 초과 | invalid와 unavailable을 구별한다. 원문 없는 실험은 빈 후보·순위와 기존 호환 상태 fallback을 남긴다. 정책 실험만 승인된 원문으로 fallback_raw를 기록한다. |
| 일부 경로 실패 | 해당 응답을 통째로 제외한다. 정상 경로와 partial을 보존한다. fallback_raw와 겹쳐도 route_state에 실패가 남아야 한다. |
| 정상 0건 / 모든 경로 실패 | 0건은 empty다. 현재 전체 실패는 실행 중단이다. 제안하는 평가에서는 **관측된** 비권한 서비스 실패만 명시적 실패 행으로 남긴다. 기존 상태는 partial, 보조 상태는 모든 경로 error다. 인프라 설정 오류·기록 누락은 실행 무효다. |
| 잘못된 검토 응답 | 원순위 유지, incomplete, 검토 실패 건수 기록. 유효한 unknown과 호출하지 않은 항목은 별도 집계한다. |
| 예기치 못한 예외, 잘못된 모드·설정·예산 | 실행 중단. 임의로 빈 결과를 만들지 않는다. 운영용 오류 코드만 출력한다. |

## 4. 평가 연결과 인계 시험

`run_pilot.py:70,84–93,113,200–209`에서 향후 전략 목록을 명시적 설정으로 받고, 준비·실행·후처리를 순서대로 호출한다. 기존 `raw/single/planned/planned_checked` 이름과 기본 조합은 유지한다. 새 비교에는 `direct_one_bm25`, `ir_one_bm25` 등 조건별 이름을 준다. 기존 `search`의 plan 인자에 Direct 출력을 넣지 않는다. 현재 단계에서 실행 가능한 검사는 아래 두 개다.

```sh
python -B -m architecture_review.contract_example -v
python -B -m architecture_review.observations -v
```

계약 시험은 동일한 단일 검색어를 표현한 두 고정 응답을 `Offline.search`로 실행한다. `negation` 한 문항 전용 gold를 만들어 `evaluate(..., "ir_replay", 10, 3)`에 넘긴다. 두 행 모두 hit=1, conflict=1이다. 실제 생성 호출은 0회다. 거부된 필드·키·중복 JSON·누락 ACL·예산 오류가 검색 전에 차단되고 권한·타임아웃·불완전 응답이 호출자에게 전파되는지도 검사한다. 예제는 정상 경로의 연결과 실패 전파만 보인다. 다목적 스케줄링, 온라인 호출, 전체 검증기, 명세 검사와 실패 행 작성은 제안 범위다.

실데이터에서는 완료된 실행 명세를 [검토의 P0 기준](REVIEW_ko.md)과 대조한 뒤 아래와 같이 기존 채점기를 쓴다. 경로와 시스템 이름은 예시다.

```sh
python -B pilot/evaluate.py gold.jsonl experiment/runs.jsonl --baseline ir_one_bm25 --pool-k 40 --k 10 --out experiment/report
```

인수 조건은 동일 승인 절의 동일 순위, 모든 경로의 ACL 동등성, 금지 문법의 ES 호출 0회, 대표 슬롯 합계 준수, 권한 거부 시 반환 0건, 실패·미검토가 포함된 전체 분모, 기존 B/C 정상 사례 회귀 통과다. 별도 개발자가 제공할 실제 출력 샘플로 지원 연산과 거부 사유를 먼저 확정한다.
