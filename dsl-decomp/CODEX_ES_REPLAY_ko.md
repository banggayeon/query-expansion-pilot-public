# Codex Cloud 후속 실험 · 실제 ES에서 순위 변화 검증

`dsl-decomp`의 최신 v3에서 시작해 새 브랜치로 진행해 줘. 이번 목표는 한 질문의 고정 조건 실험에서 나타난 후보 손실과 순위 손실이 실제 Elasticsearch에서도 재현되는지 반증하는 것이다. 합성 자료만 사용하고 Gemma, 외부 모델, 유료 API, 실제 업무 인덱스에는 연결하지 마. 테스트 수와 검색 성공 수를 분리해.

## 1. 기준선

`FACTORIAL_ko.md`, `pilot/factorial.py`, `adversarial/replay_factorial.py`, `adversarial/README.md`를 읽어. 최초 커밋 SHA와 Python 버전을 남겨. 다음 명령으로 오프라인 기준을 재현해.

```sh
python -B -m unittest discover
python -B -m unittest architecture_review.observations architecture_review.contract_example
python -B -m pilot.factorial --out local_mini
```

질문은 하나다. 야간 표기 누락, 첫 목적의 상위 후보 쏠림, 엉뚱한 현상의 문서 유무를 조합한 8개 문서 집합을 쓴다. 조건 강도 세 가지와 결합 OR·목적별 순환 선택을 교차한 48행이다. 서로 다른 독립 질문 48개로 집계하지 마.

## 2. 실제 ES 실행

기존 반례 실험처럼 로컬 일회성 ES 8.15.5 단일 노드를 준비해. 외부에 노출하지 말고 합성 전용이라는 것을 확인해. 기존 인덱스를 수정하지 마. 실행기는 127.0.0.1에만 연결하며 무작위 이름의 임시 인덱스를 생성·정리해. 포트 19215는 예시야. Docker가 불가능하면 승인된 공식 배포판이나 로컬 캐시를 확인해. 노드를 준비할 수 없으면 오류와 재시도 경로를 기록하고 ES 수치를 만들어 내지 마.

```sh
python -B -m adversarial.replay_factorial --es-port 19215 --out local_es_standard
```

동일 버전의 공식 analysis-nori를 설치할 수 있으면 별도 실행해. 미지원이면 Nori만 미실행으로 남겨. 실험용으로 직접 띄운 노드는 종료해.

```sh
python -B -m adversarial.replay_factorial --es-port 19215 --nori --out local_es_nori
```

## 3. 가설과 반례 확인

1. 엄격 조건에서 야간 표기 누락이 두 번째 목적의 정답을 후보 단계에서 제거하는가? 목적을 나누면 이 손실을 복구하는가?
2. 같은 문서 집합과 강도에서 두 방식의 후보 집합이 같아도 최종 2건이 달라지는가? 24쌍 각각을 비교해. 검색 1회와 2회의 비용 차이를 보고해.
3. 완화 조건에서 다른 현상 문서 X가 끼어드는가? MiniIndex와 실제 ES 사이에 결과가 달라지면 분석 결과, 점수, 동점 처리, 필터 중 확인 가능한 근거로 설명해. 필요시 임시 인덱스를 정리하기 전에 진단 코드를 별도 작성해.
4. 위 48행을 그대로 보존한 뒤, 차이가 난 조건이나 결론을 좌우하는 조건을 골라 문서 ID와 삽입 순서를 교환하는 대조를 추가해. 정답은 내용 기준으로 함께 재매핑해. 같은 자료로 유리한 설정을 골라 기본 결과를 바꾸지 마.

## 4. 제출

`experiments/v3_es_replay/`에 실제 명령, 환경, 원본 결과 CSV, 24쌍 비교표, 추가 대조 결과와 한국어 REPORT.md를 작성하고 새 PR을 열어 줘. 결과 CSV에는 ES 버전과 분석기를 기록해. 기존 반례 스냅샷·생성기·검색기·평가 코드를 바꾸지 마. 실행 오류로 수정이 불가피하면 별도 커밋으로 구분하고 재실행 근거를 남겨. 결론에는 가설별 지지·반례·미확인과 이 실험으로 알 수 없는 범위를 명시해. 원격 병합은 보류해.
