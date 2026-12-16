"""합성 자료 전용 로컬 ES에서 조건 강도 × 검색 분리 48행을 MiniIndex와 대조한다."""
import argparse
import csv
from itertools import groupby
from pathlib import Path

from gemma_es.demo import ACL
from gemma_es.engine import _merge
from gemma_es.fusion import fuse
from pilot import factorial as fx
from .elastic import Local


def complete(ids):
    return int("B1" in ids and bool({"A1", "A2"}.intersection(ids)))


class FactorialES(Local):
    """Local.run이 환경마다 임시 색인을 만들고 여섯 조건을 실행한 뒤 삭제한다."""

    def compare(self, cfg, path, c, tokens):
        rows = []
        for base in c["reference"]:
            groups = []
            bodies = fx.requests(cfg, base["level"], base["route"])
            for n, (route, body) in enumerate(bodies.items()):
                if body["query"]["bool"]["filter"] != ACL:
                    raise RuntimeError("합성 권한 조건 오류")
                response = self.request("POST", path + "/_search", body)
                hits = fuse(cfg, {route: response})
                targets = fx.TARGETS if len(bodies) == 1 else [fx.TARGETS[n]]
                allowed = {equipment for equipment, _ in targets}
                for hit in hits:
                    doc = c["docs"].get(hit["_id"])
                    if (hit["_index"] != cfg["index"] or not doc or doc["tenant"] != "a"
                            or doc["equipment_id"] not in allowed):
                        raise RuntimeError("권한 또는 설비 범위 밖 문서")
                groups.append((route, hits))
            pool = [hit["_id"] for hit in _merge(groups, fx.POOL)]
            top = pool[:fx.K]
            actual = dict(candidates=" ".join(pool), ranked=" ".join(top),
                          pool_hit=complete(pool), hit=complete(top), conflict=int("X" in top))
            row = dict(base, **actual, es_version=self.version, analyzer=c["analyzer"])
            row.update({"mini_" + field: base[field] for field in actual})
            row["pool_set_changed"] = int(set(pool) != set(base["candidates"].split()))
            row["ranked_changed"] = int(actual["ranked"] != base["ranked"])
            for field in ("pool_hit", "hit", "conflict"):
                row["delta_" + field] = actual[field] - base[field]
            rows.append(row)
        return rows


def replay(es, analyzer):
    def scenario(row):
        return row["gap"], row["skew"], row["distractor"]

    rows = []
    for key, subset in groupby(fx.run(), key=scenario):
        docs = {}
        for doc in fx.documents(*key):
            source = doc.copy()
            docs[source.pop("_id")] = source
        rows.extend(es.run(dict(docs=docs, reference=list(subset), analyzer=analyzer)))
    if len(rows) != 48:
        raise RuntimeError("48개 대조 조건이 필요합니다.")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--es-port", required=True, type=int,
                        help="합성 실험 전용 127.0.0.1 ES 8.15.x 포트")
    parser.add_argument("--nori", action="store_true", help="설치된 Nori 분석기로 별도 실행")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if not 1 <= args.es_port <= 65535 or args.out.exists():
        parser.error("유효한 포트와 새 출력 경로가 필요합니다.")
    es = FactorialES(args.es_port)
    analyzer = "nori" if args.nori else "standard"
    rows = replay(es, analyzer)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, table in [("results", rows), ("summary", list(fx.summarize(rows)))]:
        with (args.out / f"{name}.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    changed = sum(r["ranked_changed"] for r in rows)
    print(f"ES {es.version} {analyzer} · MiniIndex와 상위 {fx.K}개 순위가 다른 조건 {changed}/{len(rows)}")


if __name__ == "__main__":
    main()
