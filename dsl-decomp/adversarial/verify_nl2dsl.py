"""합성 전용 로컬 Elasticsearch에서 저장된 DSL을 공통 문서(E01) 또는 반례 쌍(E02)에 실행한다."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import re
import uuid

from gemma_es.fusion import _hits
from nl2dsl.experiment import DATA, read, replay
from .elastic import Local


def _load(es, path, docs):
    tenants = {}
    for doc in docs:
        source = doc.copy()
        key = source.pop("_id")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key in tenants:
            raise RuntimeError("합성 문서 ID 오류")
        tenants[key] = doc["tenant"]
        es.request("PUT", path + "/_create/" + key, source)
    if not tenants or es.request("POST", path + "/_refresh")["_shards"]["failed"] != 0:
        raise RuntimeError("합성 문서 준비 실패")
    return tenants


def _environment(es, nori):
    info = es.request("GET", "/")
    if (info.get("cluster_name") != "v3-synthetic-only" or es.version != "8.15.5"
            or info["version"]["number"] != es.version):
        raise RuntimeError("v3-synthetic-only 전용 ES 8.15.5가 필요합니다.")
    analyzer = "nori" if nori else "standard"
    return analyzer, f"es-{es.version}-{analyzer}"


@contextmanager
def _scratch(es, analyzer, docs):
    props = {f: dict(type="text", analyzer=analyzer) for f in ("title", "body")}
    props.update(tenant=dict(type="keyword"), equipment_id=dict(type="keyword"),
                 written_at=dict(type="date"))
    name = "qa-nl2dsl-" + uuid.uuid4().hex
    path = "/" + name
    created = es.request("PUT", path, dict(
        settings=dict(number_of_shards=1, number_of_replicas=0),
        mappings=dict(dynamic="strict", properties=props)))
    if created.get("index") != name or created.get("acknowledged") is not True:
        raise RuntimeError("임시 인덱스 생성 확인 실패")
    try:
        tenants = _load(es, path, docs)

        def search(body):
            try:
                result = es.request("POST", path + "/_search", body)
            except RuntimeError as exc:
                # Local.request는 HTTP 오류 응답 객체를 RuntimeError의 인자로 전달한다.
                detail = exc.args[0] if exc.args else None
                if isinstance(detail, dict) and detail.get("status") == 400:
                    raise ValueError("ES 400: " + str(detail.get("error"))) from exc
                raise
            except ValueError as exc:
                # JSON 디코딩 실패 등을 생성한 질의의 오류로 채점하지 않는다.
                raise RuntimeError("ES 요청 또는 응답 인코딩 오류") from exc
            for hit in _hits("bm25:0", result):
                if hit["_index"] != name or tenants.get(hit["_id"]) != "a":
                    raise RuntimeError("합성 인덱스 또는 권한 범위 밖 문서")
                hit["_index"] = "demo"
            return result

        yield search
    finally:
        es.request("DELETE", path)


def verify(es, out, nori=False, responses=None):
    analyzer, backend = _environment(es, nori)
    with _scratch(es, analyzer, read(DATA / "corpus.jsonl")) as search:
        return replay(out, search, backend, responses=responses)


def verify_probes(es, out, nori=False, responses=None):
    from nl2dsl.probes import replay_probes

    analyzer, backend = _environment(es, nori)

    def run_pair(docs, bodies):
        if len(docs) != 2 or any(d.get("tenant") != "a" for d in docs) or len(bodies) > 6:
            raise RuntimeError("반례 한 쌍과 최대 여섯 조건이 필요합니다.")
        result = {}
        with _scratch(es, analyzer, docs) as search:
            for arm, body in bodies.items():
                try:
                    reply = search(body)
                except ValueError:
                    result[arm] = None  # ES 400을 실제 빈 결과 []와 구분한다.
                else:
                    result[arm] = [hit["_id"] for hit in reply["hits"]["hits"]]
        return result

    return replay_probes(out, run_pair, backend, responses=responses)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--es-port", type=int, required=True, help="127.0.0.1의 합성 전용 ES 8.15.5 포트")
    parser.add_argument("--nori", action="store_true", help="설치된 Nori 분석기로 별도 실행")
    parser.add_argument("--probes", action="store_true", help="문항마다 반례 두 건만 독립 색인해 평가")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--responses", type=Path, help="저장된 모델 응답 디렉터리")
    args = parser.parse_args(argv)
    if not 1 <= args.es_port <= 65535 or args.out.exists():
        parser.error("유효한 포트와 새 출력 경로가 필요합니다.")
    if args.responses is not None and not args.responses.is_dir():
        parser.error("--responses에 기존 응답 디렉터리를 지정하세요.")

    run = verify_probes if args.probes else verify
    run(Local(args.es_port), args.out, args.nori, args.responses)


if __name__ == "__main__":
    main()
