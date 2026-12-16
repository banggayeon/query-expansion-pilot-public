# 개념별 표기 확장과 사내 실행

목적은 **같은 부품·현상을 다르게 적은 기록을 찾으면서 다른 부품이나 현상이 섞이지 않게 하는 것**이다. 기존 Nori 인덱스와 분석기 설정을 그대로 사용한다. 별도 학습, 추가 LLM 호출, 추가 검색 요청이 필요하지 않다. 기본값은 꺼짐이다.

예를 들어 아래 두 그룹을 등록하고 모델이 ‘서보 드라이브’와 ‘과전류’를 모두 요구했다면, 실행 조건은 **(서보 드라이브 OR 서보드라이브) AND (과전류 OR OC)** 가 된다. 펌프 과전류와 서보드라이브 과전압만 기록한 문서는 이 조건을 만족하지 않는다.

## 1. 연결 없이 확인하기

저장소 루트에서 Python 3.10 이상으로 실행한다. [고정 DSL](examples/concept_plan.json)과 [예시 표기 그룹](examples/concept_groups.json)을 사용한다.

```sh
python -B -m unittest tests.test_concepts tests.test_concept_replay
python -B -m gemma_es preview --config config.example.json --direct --mode bm25 --plan-file examples/concept_plan.json --concepts examples/concept_groups.json -q "EQ-29 서보 드라이브 과전류 기록 중 제목에 훈련이 있으면 제외해 줘"
```

출력의 `plan`에는 원래 응답이 있고 `requests["bm25:1"]`에는 실행할 요청이 있다. 위 예시에서 `concept_expanded_goals`는 `["g1"]`이다. 두 필수 절 안에 각각 `should`와 `minimum_should_match: 1`이 생기며 설비 필터와 제목 제외 조건은 그대로다. `bm25:0`은 항상 원문 검색이다.

## 2. 사내 용어 등록하기

[연결 설정](README.md#2-연결-설정)에 따라 `config.json`의 인덱스, 실제 필드, 모델 및 환경변수를 설정한다. 사내에서 같은 뜻으로 확인한 표기만 `concepts.local.json`에 등록한다. 아래는 합성 예시다. OC의 의미가 설비마다 다르면 공통 그룹에 넣지 않는다.

```json
[
  ["서보 드라이브", "서보드라이브"],
  ["과전류", "OC"]
]
```

- 그룹 하나는 2~8개 표기로 구성한다. 대소문자를 무시한 중복 및 여러 그룹에 걸친 동일 표기는 설정 오류다. `[]`로 끌 수 있다.
- CLI의 `--concepts`는 해당 실행에만 적용된다. Python 서비스와 `run_pilot.py`에서는 설정의 `concept_groups`에 같은 배열을 넣는다. CLI 파일이 있으면 이 배열을 대체한다.
- 파일은 로컬에서만 읽고 사전 전체를 모델에 전송하지 않는다. 확장된 검색어는 ES에 전달된다. 원문, 모델 응답, 실행 요청, 실제 사전과 결과는 사내에서만 다룬다.

## 3. 사내 모델과 ES에서 같은 계획으로 전후 비교하기

아래 명령은 채팅 모델을 처음 한 번만 호출한다. 날짜가 바뀌는 경우 세 명령에 동일한 `--as-of YYYY-MM-DD`를 추가한다. 실제 질의는 `-q`를 생략하고 각 명령에 동일한 한 줄을 입력할 수 있다. 실행 전후 비교용 `config.json`에는 `concept_groups`를 비워 둔다. 저장할 파일은 매번 새 이름을 쓴다.

```sh
python -B -m gemma_es check --mode bm25
python -B -m gemma_es plan --direct --mode bm25 -q "EQ-29 서보 드라이브 과전류 기록" --out plan.local.json
python -B -m gemma_es search --direct --mode bm25 --plan-file plan.local.json -q "EQ-29 서보 드라이브 과전류 기록" --out before.local.json
python -B -m gemma_es search --direct --mode bm25 --plan-file plan.local.json --concepts concepts.local.json -q "EQ-29 서보 드라이브 과전류 기록" --out after.local.json
```

두 검색에서 `goals[0].own_top`을 비교한다. `hits`에는 조건에 따라 원문 결과가 섞일 수 있다. `concept_expanded_goals`가 빈 배열이면 적용된 목적이 없다. `warnings`의 `concept_expansion_skipped`는 확장 후 검증에 실패해 그 목적의 기존 절을 사용했다는 뜻이다. 검색 전에 실제 요청을 보려면 같은 인자로 `search` 대신 `preview`를 쓰고 `--out` 경로를 바꾼다.

- 일상적인 단일 실행은 `python -B -m gemma_es search --direct --mode bm25 --concepts concepts.local.json`으로 가능하다.
- 중간 표현을 쓰려면 위 세 명령에서 `--direct`를 뺀다. 단일 목적은 `plan`에만 `--single`을 추가한다. 여러 목적을 허용하면 각 목적의 `own_top`을 따로 본다.
- 사용자별 접근 조건이 필요한 서비스에서는 인증된 서버가 만든 `user_filters`를 전달한다. 아래의 `cfg`, `query`, `user_filters`는 서비스에서 준비한 값이다. 기존 ES 접근 권한을 유지한다.

```python
from gemma_es.config import load_concepts
from gemma_es.direct import DirectEngine

cfg = dict(cfg, concept_groups=load_concepts("concepts.local.json"))
engine = DirectEngine(cfg)
result = engine.search(query, mode="bm25", user_filters=user_filters)
```

## 4. 적용 범위와 판단 기준

- 직접 생성 A는 원래 DSL 검증 직후, 중간 표현 B와 복수 목적 계획은 Resolver 변환 직후에 적용한다. `plan` 파일은 변경하지 않는다. 생성기가 누락한 필수 개념을 추측하거나 기존의 넓은 OR를 AND로 바꾸지 않는다.
- 원문에 등장하는 등록 표기와 일치하는 긍정 `match`·`multi_match`를 처리한다. 같은 필드와 옵션의 인접한 `must`로 나뉜 복합어도 지원한다. 한 절의 여러 단어가 AND로 묶여 있으면 필드 범위를 유지한 채 표기 조합을 만든다.
- 원문에서 따옴표로만 제시한 표현, 구문 검색, 개별 절의 최소 토큰 수, 선택 가점, 제외, 필터, `scope`, 권한 및 벡터 입력은 확장하지 않는다. 직접 생성에서 설비별 제약 때문에 전체 질의가 kNN 필터로 쓰이면 해당 필터에도 같은 확장 조건을 반영한다.
- 새 절은 기존 필드·가중치를 유지한다. 조합이 12개를 넘거나 깊이·노드·작업량 등 검증 한도를 넘으면 해당 목적은 기존 절로 되돌린다. 순위는 바뀔 수 있으므로 신규 근거와 누락된 근거를 함께 센다.
- 동일한 질의, 계획, 권한, 인덱스, 후보 수로 비교한다. 새 표기로만 적힌 정답을 추가로 찾고 상위 3건에서 기존 근거 손실과 지정 오답 증가가 없을 때 해당 그룹의 확대 적용을 검토한다. 손실이 생기면 문제가 된 그룹을 제외하거나 적용 범위를 좁힌다.

### 합성 자료 재현

아래 명령은 저장된 응답을 MiniIndex에서 재생한다. `--concepts`를 빼고 다른 출력 경로를 지정하면 기존 결과를 재현할 수 있다. 사내에서 이미 생성한 nl2dsl 응답이 있다면 두 명령에 동일한 `--responses 응답폴더`를 추가한다. `COMPLETE.json`의 `concept_groups_sha256`으로 사전이 같은지 확인할 수 있다.

```sh
python -B -m nl2dsl.experiment --out local_concept_common --concepts examples/concept_groups.json
python -B -m nl2dsl.probes --out local_concept_pairs --concepts examples/concept_groups.json
```

기존 10문항에서 A·B·AD·BD 각각의 결과는 다음과 같다.

| 측정 항목 | 기존 | 예시 그룹 적용 |
|---|---:|---:|
| 공통 53건에서 상위 3건에 근거 확보 | 10/10 | 10/10 |
| 공통 53건에서 지정 오답 혼입 | 0/10 | 0/10 |
| 대조 문서 쌍에서 정답 포함 | 1/10 | 2/10 |
| 대조 문서 쌍에서 지정 오답 포함 | 0/10 | 1/10 |
| 대조 문서 쌍에서 정답만 반환 | 1/10 | 1/10 |

변화는 q05 한 문항에서 발생했다. 붙여 쓴 ‘서보드라이브’ 문서에서 ‘OC 1건’과 ‘OC 0건’이 함께 검색됐다. 표기 확장으로 후보 누락을 줄였지만 실제 발생 여부는 여전히 별도 판단이 필요하다. 사내 모델과 실제 ES에서의 효과는 미측정이다.

## 향후 확장 가능성

검색 결과와 누락된 근거를 비교해 생성 지침이나 DSL을 자동으로 수정하는 단계를 나중에 추가할 수 있다. 현재 구현은 검색 결과에 따라 DSL을 변경하거나 재시도하지 않는다.
