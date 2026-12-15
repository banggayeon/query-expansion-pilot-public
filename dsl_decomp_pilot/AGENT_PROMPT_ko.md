# 사내 에이전트 실행 지시문

이번 목표는 기존 검색 환경에서 Gemma 4와 Elasticsearch의 실제 연동 가능성과 대표 실패 원인을 확인하는 것이다. 성능 우열 확정과 운영 반영은 보류한다. 이 폴더 안의 DIRECT_ko.md, README.md 연결 설정, PILOT_ko.md 입력 형식을 읽고 아래 순서대로 가능한 단계까지 직접 실행해 줘.

1. 기존 BM25·Dense 호출, 권한 필터, 인덱스 필드와 분석기, 날짜 의미, 임베딩 모델·차원·prefix, Gemma 요청/응답 형식과 평가 ID를 확인해. 운영 코드와 인덱스는 변경하지 말고 필요한 연결 코드는 별도 로컬 어댑터에 한정해. 승인된 내부 서비스만 사용하고 인증 정보, 질의, 결과, 원문, 내부 주소는 외부 전송이나 Git 커밋 금지. 사용자별 권한 필터가 필요하면 인증된 서버 경로에서만 실행하고 CLI 제한을 풀지 마.
2. Python 3.10 이상에서 이 폴더를 작업 경로로 삼아 아래 오프라인 검사를 실행해. 출력 경로는 매번 새로 지정해.
   
   ```sh
   python -B -m unittest discover
   python -B run_pilot.py --demo --controlled --mode hybrid --out local_demo
   python -B pilot/evaluate.py examples/pilot_gold.jsonl local_demo/bm25/runs.jsonl --baseline single --out local_demo/bm25/report
   python -B pilot/evaluate.py examples/pilot_gold.jsonl local_demo/hybrid/runs.jsonl --baseline single --out local_demo/hybrid/report
   ```

3. 내부 로컬 설정으로 매핑을 검사하고 DIRECT_ko.md 1절에 따라 합성 질문 한 건의 plan → preview → 읽기 전용 검색을 확인해. 실제 호출 여부, 스키마 오류, 필드·날짜·부정 조건의 오류를 구분해. 연결이나 권한 문제는 우회하지 말고 막힌 단계와 필요한 설정명만 남겨.
4. 승인된 질문이 있으면 우선 3~5건, 최대 10건만 실행해. ID·약어, 표현 불일치, 동일 사건 복합 조건, 독립 비교를 포함하고 선행 결과 의존형은 지원 한계로 별도 표시해. 질문(qid, query)과 사람이 검토한 gold를 분리해. gold가 없으면 연동과 출력 검토까지만 하고 정답을 추정하지 마.
5. DIRECT_ko.md 2절의 --controlled --pool-k 40 --k 10을 사용해. 같은 권한·시점·질문으로 raw(원문), direct(직접 DSL), single(단일 계획), planned(선택적 분해)를 비교해. Dense가 준비되면 --mode hybrid 한 번으로 BM25와 공통 Dense 결합 결과를 모두 얻고, 아니면 --mode bm25만 실행해. 본문 검증과 조건 강도 변경은 이번에 섞지 마.
6. BM25에서 direct와 single의 조건 보존을 먼저 보고 single과 planned의 분해 효과를 따로 봐. 실제 분해 여부와 과도한 필터, 누락, fallback, 부분 성공을 구분해. 진단 로그에 없는 DSL이나 판단 근거는 미확인으로 남기고 재생성한 출력을 원 실행과 동일시하지 마. raw를 현행 운영 시스템으로 간주하지 마.
7. 로컬 REPORT.md에 환경 점검표, 실제 실행 명령(비밀값 제외), 방식별 전체 시도·성공·실패·fallback 수, 채점 가능 시 pool_hit@40·hit@10·질문별 승패, 익명화한 실패 예시와 다음 조치를 정리해. 호출 수와 공유 비용을 구분하고 데모와 실측을 분리해. 소표본으로 채택 결론을 내리지 마. 실행 불가 항목과 이유도 알려줘.
