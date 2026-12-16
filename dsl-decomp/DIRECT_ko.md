# Gemma 4 직접 DSL 생성과 v2 비교 실험

> v3 비교에는 [폴더 전체 검증 및 채점](V3_ko.md)을 사용한다. 아래 기록은 개별 모드 재채점과 v2 구현을 설명한다.

**먼저 `controlled/bm25`에서 direct와 single을 비교한다.** 두 방식 모두 한 번의 모델 호출로 한 개의 검색을 만든다. direct는 실제 ES 필드 경로와 네이티브 Query DSL을 출력한다. single은 v2의 중간 표현을 출력하고 Resolver가 변환한다. 같은 질문에서 single과 planned의 차이를 보면 선택적 분해의 영향을 따로 확인할 수 있다.

## 연결 없는 재현

이 폴더에는 필요한 코드가 모두 포함되어 있다. Python 3.10 이상에서 run_pilot.py가 있는 경로로 이동한다. 원본 배포판의 verification 로그는 제외했다.

```sh
python -X utf8 -B run_pilot.py --demo --controlled --mode hybrid --out local_demo
python -X utf8 -B pilot/evaluate.py examples/pilot_gold.jsonl local_demo/bm25/runs.jsonl --baseline single --out local_demo/bm25/report
python -X utf8 -B pilot/evaluate.py examples/pilot_gold.jsonl local_demo/hybrid/runs.jsonl --baseline single --out local_demo/hybrid/report
```

데모는 합성 문서 14건과 질문 3건에 고정 모델 출력·벡터를 적용한다. 실제 Gemma와 ES 서버로 전송하지 않는다. `--out`은 매번 비어 있는 새 경로를 지정한다. 평가 시 기준선을 바꾸려면 다른 출력 경로로 채점한다.

## 사내 실행

기존 v2의 `config.json`, `GEMMA_CHAT_URL`, `ES_URL`, `EMBED_URL`, 인증 헤더 및 CA 설정을 그대로 사용한다. 새 설정 키는 없다. 처음 연결하는 경우 [README](README.md)의 설정 표를 참고한다. 임베딩 없이 먼저 시험하려면 모든 명령에서 `--mode bm25`를 사용한다.

### 1. Gemma가 쓴 DSL을 먼저 확인

```sh
python -X utf8 -B -m gemma_es check --mode bm25
python -X utf8 -B -m gemma_es prompt --direct -q "EQ-17 온도 알람"
python -X utf8 -B -m gemma_es plan --direct -q "EQ-17 온도 알람" --out direct.local.json
python -X utf8 -B -m gemma_es preview --direct --plan-file direct.local.json --mode bm25 -q "EQ-17 온도 알람"
python -X utf8 -B -m gemma_es search --direct --plan-file direct.local.json --mode bm25 -q "EQ-17 온도 알람"
```

`prompt`는 모델 입력만 보여 준다. `plan`은 실제 모델을 한 번 호출한다. 저장된 파일도 실행 전에 다시 검사한다. 검증 예외가 발생하면 파일 실행을 중단한다. `preview`는 ES를 호출하지 않는다. 저장 없이 바로 조회하려면 `python -X utf8 -B -m gemma_es search --direct --mode hybrid` 실행 후 표준 입력으로 질문 한 줄을 준다. 가상 질의가 아닌 경우 셸 이력에 주의한다. `--debug`에는 접근 조건·질의·문서가 포함될 수 있다.

### 2. 동일 질문과 정답으로 A·B·C 비교

질문과 정답은 [PILOT_ko.md](PILOT_ko.md)의 JSONL 형식을 사용한다. 질문 파일은 qid와 query만 허용한다. 정답 파일은 채점할 때만 읽는다. 아래 기준일을 실제 평가일로 교체한다.

```json
{"qid":"q1","query":"EQ-17 온도 알람을 리셋 외의 방법으로 복구한 사례"}
```

정답 예시의 문서 ID는 실제 `_index/_id` 값으로 교체한다.

```json
{"qid":"q1","group":"조치 효과","sets":[["notes/R1"]],"conflicts":["notes/R2"]}
```

**BM25만 필요한 경우** 아래 명령을 쓴다. 임베딩 요청은 0회다.

```sh
python -X utf8 -B run_pilot.py --input questions.jsonl --config config.json --as-of 2026-12-15 --controlled --mode bm25 --pool-k 40 --k 10 --out lex
python -X utf8 -B pilot/evaluate.py gold.jsonl lex/bm25/runs.jsonl --baseline single --pool-k 40 --k 10 --out lex/bm25/report
```

**Dense까지 비교할 경우** 아래 한 번의 실행으로 두 결과를 만든다. 앞 명령을 먼저 실행할 필요가 없다. 각 방식이 만든 계획을 고정해 두 실험에서 공유한다. 어휘 검색의 요청 크기는 실제로 다르게 전송한다.

```sh
python -X utf8 -B run_pilot.py --input questions.jsonl --config config.json --as-of 2026-12-15 --controlled --mode hybrid --pool-k 40 --k 10 --out paired
python -X utf8 -B pilot/evaluate.py gold.jsonl paired/bm25/runs.jsonl --baseline single --pool-k 40 --k 10 --out paired/bm25/report
python -X utf8 -B pilot/evaluate.py gold.jsonl paired/hybrid/runs.jsonl --baseline single --pool-k 40 --k 10 --out paired/hybrid/report
```

| 실험 | raw | direct · A | single · B | planned · B+C |
|---|---|---|---|---|
| 통제 BM25 | 원문 40 | 직접 DSL 40 | 변환 DSL 40 | 분해한 고유 요청끼리 40 분배 |
| 통제 Hybrid | 원문 20 + 공통 Dense 20 | 직접 DSL 20 + 공통 Dense 20 | 변환 DSL 20 + 공통 Dense 20 | 분해 요청끼리 20 분배 + 공통 Dense 20 |
| Gemma 생성 횟수 | 0 | 1 | 1 | 1 |

- 통제 실험은 생성 방식마다 원문 복구 검색을 추가하지 않는다. 같은 방식·실험 안에서 동일한 어휘 요청은 한 번만 보낸다. 목적별 어휘 순위를 v2와 같은 순환 순서로 결합하고 문서 ID를 중복 제거한다. 응답이 짧아도 남는 예산은 재배분하지 않는다. 홀수 슬롯은 어휘에 한 칸 더 준다. 어휘 예산은 `max_goals` 이상이어야 한다.
- 통제 Hybrid는 질의마다 한 번 실행한 **서버 접근 조건만 적용된 원문 Dense 목록**을 네 방식이 공유한다. 합쳐진 어휘 순위와 이 Dense 순위에 공통 설정의 가중 RRF를 적용한다. 이 실험에서는 어휘의 날짜·제외어·설비 조건을 어긴 문서가 Dense에서 다시 들어올 수 있다. 제약을 보장하는 서비스 결과로 쓰지 않는다.
- 40 대 20+20은 고정 예산의 배분 비교다. 같은 어휘 후보에 Dense만 더한 효과는 Hybrid의 `diagnostics.jsonl`에 있는 `before_dense` 상위 K와 같은 행의 최종 `runs.jsonl` 순위를 대조한다. `before_dense`에 없는 문서가 Dense 기여분이다.
- 통제 실험에서 생성·검증 실패는 빈 후보, `partial`, `plan_failure`로 기록하고 분모에 남긴다. 실패한 DSL을 전송하거나 원문 정답을 대신 부여하지 않는다. 모든 생성 어휘 요청이 오류라면 Dense 점수도 주지 않는다. **정상적으로 응답한 0건**에는 Dense를 결합한다. 개별 오류는 `issues`, 빈 검색은 `returned`로 구분한다. 권한 실패나 공통 기준선 요청 실패 시 중단된 결과는 채점하지 않는다.
- `runs.jsonl`의 호출 수는 각 실험을 독립적으로 보았을 때의 귀속치다. 실제 물리 호출은 두 폴더의 `diagnostics.jsonl`에서 `physical_calls`를 합산한다. shared Dense는 hybrid/raw, 생성 호출은 각 bm25 행에 한 번씩 기록한다. 공유 호출이 있어 통제 실험에서 방식별 종단 지연은 공란으로 두고 `prepare_ms`, `retrieval_ms`, `common_dense_ms`를 구분한다. 같은 슬롯 수가 토큰 수나 서버 부하까지 같다는 뜻은 아니다.
- `summary.csv`에서 충분한 근거 묶음의 `pool_hit@40`, `hit@10`, `n_partial`, `empty_rate`, `conflict@3`과 `filled@3`을 함께 본다. `per_query.csv`에서 direct가 single 대비 잃거나 얻은 질문을 먼저 확인한다. 통제 실험의 승패에는 생성 실패도 포함된다. 모델의 필드 해석 오류와 검색기 자체의 실패를 구분하려면 진단 기록을 함께 읽는다.

### 3. 기존 v2 운영 정책과 비교

```sh
python -X utf8 -B run_pilot.py --input questions.jsonl --as-of 2026-12-15 --include-single --include-direct --mode hybrid --out service
python -X utf8 -B pilot/evaluate.py gold.jsonl service/runs.jsonl --baseline raw --out service/report
```

기존 실행기는 그대로이며 `--include-direct`로 direct를 추가한다. 기존 원문 복구, 물리 요청 중복 제거, 슬롯 분배, 부분 오류 처리와 실제 호출 계측을 따른다. `--verify`는 기존 planned_checked 실험에만 적용된다. `--controlled`와는 함께 쓸 수 없다. direct는 어휘 검색을 실행하지 않는 dense 전용 모드와 결합할 수 없다.

v2 정책의 direct는 원문과 단일 DSL을 검색한다. 모델이 생성한 `query`를 바깥 `bool.must`에 그대로 넣고 서버의 권한 필터는 별도 `bool.filter`에 둔다. 필수 키워드를 벡터 경로에도 강제하려면 최상위 bool.filter에 넣는다. bool.must의 점수용 텍스트는 벡터에 강제하지 않는다. 최상위 filter와 must_not은 목적별 knn.filter에도 적용한다. OR 내부에 설비별 필터처럼 분리할 수 없는 제약이 있으면 전체 네이티브 절을 벡터 필터로 사용한다. 이 경우 의미 검색의 추가 회수 폭이 좁아질 수 있다. 별도 의미 재작성은 생략하며 벡터 입력은 원문이다. 제약이 없으면 v2 규칙에 따라 원문 검색과 섞일 수 있다.

일반 `search`에서 모델 검증 실패 시 `hits`는 비우고 원문 후보만 `recovery_hits`에 둔다. 운영 비교 실행기는 기존의 `fallback_raw` 정책으로 원문을 채점한다. 제약이 있는 경우 복구 전용 후보는 `candidates`에 합치지 않는다. 운영 결과와 통제 결과는 실험 목적과 후보 구성이 다르므로 같은 표에 합산하지 않는다.

## 생성 계약과 검증 경계

모델에는 원문, KST 기준일, 허용된 실제 검색 필드와 타입·설명만 제공한다. 응답은 다음과 같은 단일 JSON 객체다. keyword 필드의 term·terms에는 원문에 근거한 값만 허용한다. 모델이 인덱스와 검색 본문 옵션을 바꿀 수 없다. 본문 검색어의 의미는 별도 확인이 필요하다.

```json
{
  "query": {
    "bool": {
      "filter": {"term":{"equipment_id":"EQ-17"}},
      "must": {
        "dis_max": {
          "queries": [
            {"match_phrase":{"body":{"query":"온도 알람","slop":2,"boost":2}}},
            {"multi_match":{"fields":["title^1.6","body"],"query":"온도 알람","type":"most_fields","minimum_should_match":"75%"}}
          ],
          "tie_breaker":0.2
        }
      },
      "should":[{"match":{"body":{"query":"복구","boost":1.5}}}],
      "minimum_should_match":0
    }
  }
}
```

검증기는 원본 DSL을 B의 중간 표현으로 변환하거나 잘못된 절을 조용히 삭제하지 않는다. `dis_max`, `constant_score`, `exists`, `terms`, 필드별 가중치와 `tie_breaker`를 직접 지정할 수 있다.

| 항목 | 검사 내용 |
|---|---|
| 본문 | match, match_phrase, multi_match의 best_fields·most_fields·phrase. multi_match에는 허용된 fields 명시. operator and/or, slop 0~10, boost 0.1~5, tie_breaker 0~1 |
| 정형 | prefilter가 켜진 실제 keyword에 term 또는 최대 12개 terms. 패턴과 원문 근거 검사. date에 range의 gt/gte/lt/lte 허용. 시간대가 있는 ISO 8601 시각만 사용 |
| 논리 | bool 중첩과 단일·배열 절. minimum_should_match는 정수 또는 퍼센트. 혼합 bool의 생략된 최소 일치 수, 넓은 부정 및 필드별 AND는 경고하고 원본을 유지 |
| 요청 상한 | 루트 깊이 0부터 최대 5, 전체 32노드, 목록당 12개, 검색어당 180자, multi_match 필드 최대 16개, 재직렬화 32,000바이트. 필드 수 × 길이 추정치 × (1+slop) 등의 누적치 768 이하 |
| 차단 | 알 수 없는 키·필드·연산자, 임의 _source·인덱스·size·집계, 스크립트, 패턴 확장, terms lookup, 원시 벡터, 전체 조회 및 순수 부정 |
| 권한 | 서버 설정 base_filters와 인증 코드가 넘기는 user_filters가 모든 경로에 독립 적용된다. require_user_filters=true에서 필터가 없으면 검색 전 중단한다. ACL은 인증 서버와 ES 권한 정책도 함께 유지해야 한다 |

사용자별 필터가 필요한 환경에서는 CLI가 자동으로 권한을 추론하지 않는다. 기존 `run_arm(..., arm="direct", user_filters=filters)` 또는 `pilot.controlled.compare_query`를 인증된 서버에서 호출한다. filters에는 인증된 서버가 생성한 ES 절만 넣는다.

```python
from datetime import date
from pilot.controlled import compare_query
from run_pilot import allocate

# cfg는 load_config 결과, clients는 기존 어댑터 또는 기본 HTTP용 None이다.
rows = list(compare_query(cfg, clients, qid, query, date(2026, 12, 15), filters,
                          pool=40, k=10, hybrid=True, offline=False, allocate=allocate))
```

## 변경 내역과 검증 결과

| 파일 | 변경 |
|---|---|
| `gemma_es/prompts/direct_ko.txt`, `direct.py`, `direct_validator.py` | 직접 생성 프롬프트, ES 요청 연결, 독립 검증기 |
| `gemma_es/engine.py`, `__main__.py` | 기존 경로를 재사용하는 확장 지점과 --direct 옵션 |
| `run_pilot.py`, `pilot/controlled.py` | v2 비교군과 동일 계획을 쓰는 통제 실험 |
| `examples/direct.json`, `single_compare.json` | 미리 작성한 직접 DSL과 한 목적 비교용 계획 |
| `tests/mini_index.py`, `tests/test_direct_*.py` | 합성 검사기 지원 범위 확대와 신규 회귀 검사 |
| `README.md` | 이 안내서로 연결. 기존 평가기와 B·C 프롬프트는 유지 |

원본 ZIP SHA-256은 `649399d574b6d006808ac759c7326e45ab1c73e396454928474c415bfdf5f9c0`이다. Python 3.12에서 기존 99개와 새 회귀 44개, 합계 143개를 확인했다. 기존 테스트 파일의 테스트 항목은 삭제하거나 완화하지 않았다. 로컬 HTTP 요청, 접근 거부, 필드·비용 경계, 실패 점수, 예산 및 중복 제거, 평가기 호환을 검사했다.

| 합성 질문 | direct 통제 BM25 | direct 통제 Hybrid 상위 3건 |
|---|---|---|
| 날짜·구문·제외 조건 | N1, N2 | N1, N2, N3 |
| 두 설비의 서로 다른 현상 | 빈 결과 | H1, H2, V1 |
| 리셋 이외의 복구 | R1, R2 | R1, R2, N2 |

첫 질문의 N3는 제외 문구를 포함한다. 둘째 질문의 H2는 설비가 다르다. Dense를 공유하는 조건에서 충분한 근거를 찾았어도 충돌 문서가 상위에 들어올 수 있음을 보여주는 재현 사례다. 일반 v2 운영 경로의 direct는 첫 질문에서 N1과 N2만 반환했고 둘째 질문에서는 복합 조건을 보존해 빈 결과를 반환했다.

실제 Gemma 4 생성 성공률, ES 분석기, 근사 kNN, 실행 시간과 우열은 검증하지 않았다. 날짜 형식과 순서를 검사해도 모델이 계산한 날짜가 질문과 일치하는지 보장하지 않는다. 토큰 확장, 서버 부하, 의미상 부정·원인·선후 관계도 별도 점검한다. 테스트용 MiniIndex의 단어·순방향 구문·점수와 고정 벡터는 실제 ES와 다르다. ES 필드·권한·서버 설정에 따라 유효한 쿼리도 실제로 거절될 수 있다.

ES 8.15.5 참조 문서 · [bool](https://github.com/elastic/elasticsearch/blob/v8.15.5/docs/reference/query-dsl/bool-query.asciidoc) · [multi_match](https://github.com/elastic/elasticsearch/blob/v8.15.5/docs/reference/query-dsl/multi-match-query.asciidoc) · [dis_max](https://github.com/elastic/elasticsearch/blob/v8.15.5/docs/reference/query-dsl/dis-max-query.asciidoc) · [range](https://github.com/elastic/elasticsearch/blob/v8.15.5/docs/reference/query-dsl/range-query.asciidoc)
