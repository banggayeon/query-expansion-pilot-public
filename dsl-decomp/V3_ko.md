# v3 · 질의 변환이 검색에 기여했는지 확인하기

먼저 원문에서 찾던 근거가 사라지는지 본다. 다음으로 같은 질문에서 직접 생성과 단일 계획, 단일 계획과 선택적 분해의 승패를 비교한다. 하이브리드에서만 얻은 근거가 있으면 공통 Dense가 어떤 문서를 보탰는지 확인한다.

[데모 보고서](examples/v3/DEMO_ko.md) · [BM25 상세](examples/v3/bm25_attribution.csv) · [하이브리드 상세](examples/v3/hybrid_attribution.csv) · [조건 강도 실험 48행](examples/v3/factorial.csv)

## 오프라인 재현

Python 3.10 이상 표준 라이브러리로 `run_pilot.py`가 있는 폴더에서 실행한다. 아래 명령은 실제 모델이나 ES를 부르지 않는다. 테스트에는 로컬 모의 HTTP 서버가 포함된다. 출력 경로는 매번 새로 지정한다.

```sh
python -B -m unittest discover
python -B run_pilot.py --demo --controlled --mode hybrid --audit-plans --out local_run
python -B -m pilot.report local_run --gold examples/pilot_gold.jsonl --out local_report
python -B -m pilot.meaning prepare examples/conditions.jsonl local_run/bm25/diagnostics.jsonl --out local_review
python -B -m pilot.factorial --out local_factorial
```

- `local_report/REPORT.md`에 방식별 성공, 원문 대비 이득·손실, 지정 오답, 빈 결과, 호출 수가 나온다. 합성 데모에서는 네 방식 모두 BM25 2/3, 하이브리드 3/3이었다. 비교 질문에서 어휘 후보가 모두 비었고 공통 Dense로 두 근거를 확보했다. 이 질문의 하이브리드 상위 10개에는 지정 오답도 포함된다.
- `local_review/worksheet.txt`와 `ratings.csv`는 검수자용이다. 중복을 합친 39개 판정을 사람이 작성한 뒤 [검수 방법](MEANING_ko.md)에 따라 방식별 48개 조건으로 복원한다. 이 자료는 자동으로 채점되는 검색 지표와 별개다.
- `local_factorial/summary.csv`에는 한 질문, 여덟 합성 문서 집합, 세 조건 강도, 두 검색 방식으로 만든 48개 실행이 집계된다. [고정 조건 실험](FACTORIAL_ko.md)에서 같은 후보를 얻어도 목적별 순서 배정만으로 적중이 달라지는 상황을 확인한다. 검수에서 얻는 48개 조건 판정과 구분한다.

## 비교 설계

| 질문 | 비교 | 해석 한계 |
|---|---|---|
| 변환이 도움이 됐나 | 같은 모드의 raw 대비 direct, single, planned | raw는 원문 검색이다. 현행 운영 시스템의 성능에는 별도 기준선이 필요하다. |
| 누가 검색 절을 작성하는 편이 나은가 | direct 대 single | direct에는 추가 연산자가 있다. 두 구현 차이를 포맷 하나의 인과 효과로 일반화하지 않는다. |
| 분해를 허용하면 좋아지나 | single 대 planned | 각각 생성한다. 목적 수가 1개일 수도 있다. 실제 분해 빈도와 검색 횟수를 함께 본다. |
| 조건 강도와 분해는 어떻게 상호작용하나 | 고정한 조건 묶음의 OR 대 목적별 순환 선택을 세 강도에서 비교 | 합성 메커니즘 검증이다. 실제 모델의 계획 능력은 측정하지 않는다. |
| Dense가 어떻게 기여했나 | 같은 하이브리드 실행의 어휘 후보, Dense 후보, 결합 전후 순위 | 40개 BM25와 20+20은 예산 배분까지 바뀐다. 공통 Dense에는 생성된 질의 조건이 강제되지 않는다. |

## 실험을 실행하고 검증하는 방법

[사내 지시문](AGENT_PROMPT_ko.md)의 순서를 따른다. 사용자별 권한 조건이 필요하면 CLI를 사용하지 말고 인증된 서버 코드에서 다음과 같이 호출한다. `items`는 동일한 접근 범위의 `(qid, query, client)` 튜플 목록이다. 요청별 어댑터는 기존 클라이언트와 같은 chat, embed, search 메서드를 제공해야 한다. 인증 실패를 일반 오류로 바꾸지 않는다.

```python
from pathlib import Path
from types import SimpleNamespace
from pilot.controlled import run_comparison
from run_pilot import allocate

def run_internal(cfg, items, ref, authorized_filters, output, version_tag,
                 gold_hash=None, allow_local_review=False):
    args = SimpleNamespace(out=Path(output), mode="hybrid", demo=False,
                           pool_k=40, k=10, snapshot=version_tag,
                           gold_sha256=gold_hash, audit_plans=allow_local_review)
    run_comparison(cfg, items, ref, authorized_filters, args, allocate)
```

실행 폴더에 `MANIFEST.json`을 먼저 쓴다. 모든 예정 질문 × 네 방식 × 모드에 대해 실행과 진단이 일치하고, 경로·예산·순위·실패 상태가 검증된 경우에만 `COMPLETE.json`이 생긴다. `python -B -m pilot.report local_run`으로 정답 없이도 검증할 수 있다. 생성 실패는 적중 0으로 포함한다. 권한 실패나 원문 기준선 호출 오류로 중단된 실행은 채점하지 않는다.

- `--snapshot`에는 실제 색인 스냅샷, 분석기·동의어, 모델·임베딩 리비전과 생성 설정을 추적할 수 있는 내부 버전 식별자를 전달한다. 프로그램은 이 문자열의 해시만 남긴다. 임의로 지정한 이름이 실제 서버의 동일성을 증명하지는 않는다.
- `--gold-sha256`에는 미리 확정한 정답 파일의 바이트 단위 SHA-256을 전달한다. 검색 실행기는 정답 원문을 받지 않는다. 생략한 경우 채점 시점의 해시만 보고한다. 줄바꿈이 달라져도 파일 해시는 바뀐다.
- `--audit-plans`는 기본으로 꺼져 있다. 켜면 모델이 만든 검증 통과 계획과 어휘 검색 절을 진단에 남긴다. 서버가 앞에 붙인 권한 필터와 요청의 문서 본문은 검수용 사본에 넣지 않는다. 질의 원문, 내부 필드 이름과 모델 생성 내용이 포함될 수 있으므로 로컬 저장이 허용된 경우에만 사용한다. 기본 진단도 문서 ID와 경로별 순위를 담는다.
- 실행 폴더를 통째로 보관하고 접근 권한과 보존 기한을 적용한다. 해시는 실수로 혼합되거나 수정된 결과를 찾는다. 서명이나 익명화 기능은 없다. v2 로그에는 v3 명세가 없어 기존 평가기로만 재채점할 수 있다.

## 출력 읽는 순서

1. `REPORT.md`와 `provenance.json`에서 모의 실행 여부, 기록한 버전과 비용을 본다. 모드별 `summary.csv`와 `per_query.csv`는 raw 기준이다.
2. `pairs.csv`의 비교 방향은 baseline → trial이다. `delta=1`은 최종 근거 확보 개선, `-1`은 손실이다. `pool_delta`와 함께 보면 후보 손실과 순위 손실을 구분할 수 있다.
3. [지표 사전](METRICS_ko.md)을 참고해 `attribution.csv`에서 원문 성공을 잃은 문항과 Dense로 회복된 문항을 먼저 읽는다. `route_contributions.csv`로 최종 목록에서 빠진 목적을 확인한다. 지정 오답이 줄어도 빈 결과가 늘면 별도로 보고한다.
4. 계획 생성·어휘 실행·Dense 보완·실제 의미 보존을 구분한다. 원문 복구가 있는 서비스 모드와 `--controlled`를 섞지 않는다. 고정 예산과 실제 요청 횟수, 지연 시간도 구분한다.
