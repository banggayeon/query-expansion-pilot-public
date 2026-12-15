"""고정한 두 가지 근거 요건에서 조건 강도와 검색 경로 분리를 교차한다."""
import argparse
import csv
from itertools import product
from pathlib import Path

from gemma_es.demo import ACL, REF, example_config
from gemma_es.dsl import access_filters, requests_for, resolve
from gemma_es.engine import _merge
from gemma_es.fusion import fuse
from tests.mini_index import MiniIndex

QUERY = "EQ-17 온도 점검과 EQ-28 진동 점검을 각각 찾아 줘. 야간 우선."
TARGETS = (("EQ-17", "온도"), ("EQ-28", "진동"))
LEVELS = ("strict", "balanced", "relaxed")
ROUTES = ("combined", "split")
POOL, K = 4, 2


def documents(gap, skew, distractor):
    def doc(key, equipment, title, body, tenant="a"):
        return dict(_id=key, equipment_id=equipment, title=title, body=body, tenant=tenant)

    docs = [
        doc("A1", "EQ-17", "온도 점검", "야간"),
        doc("B1", "EQ-28", "기록", "진동 점검" if gap else "진동 점검 야간"),
        doc("U", "EQ-17", "온도 점검 야간", "", "b"),  # 권한 밖
        doc("W", "EQ-99", "진동 점검 야간", ""),        # 대상 밖
    ]
    if skew:
        docs.append(doc("A2", "EQ-17", "정기 점검", "온도 야간"))
    if distractor:
        docs.append(doc("X", "EQ-28", "야간 점검", "온도"))  # 설비와 현상이 뒤바뀜
    return docs


def requests(cfg, level, route):
    if level not in LEVELS or route not in ROUTES:
        raise ValueError("지원하지 않는 실험 조건")
    acl = access_filters(cfg, ACL)
    goals = []
    for equipment, topic in TARGETS:
        # 모든 셀에서 점수 절은 같다. 필터에 복제할 단어 수만 바꾼다.
        required = {"strict": [topic, "야간"], "balanced": [topic], "relaxed": []}[level]
        filters = [dict(field="equipment", op="eq", value=equipment)]
        filters.extend({"match": word} for word in required)
        rank = dict(must=[{"match": "점검"}], should=[{"match": topic}, {"match": "야간"}],
                    minimum_should_match=0)
        goals.append(dict(need=f"{equipment} {topic} 점검", scope={"filter": filters},
                          rank=rank, verify=[]))
    compiled = resolve(cfg, QUERY, dict(goals=goals, unresolved=[]), REF)
    groups = [{"bool": {"filter": [g["scope"]], "must": [g["rank"]]}} for g in compiled]
    leaves = groups if route == "split" else [{"bool": {"should": groups, "minimum_should_match": 1}}]
    bodies = {}
    for i, leaf in enumerate(leaves, 1):
        batch, _ = requests_for(cfg, acl, "bm25", i, QUERY, rank=leaf)
        bodies.update(batch)
    return {key: dict(body, size=POOL // len(bodies)) for key, body in bodies.items()}


def run():
    cfg = example_config()
    cells = {(level, route): requests(cfg, level, route) for level, route in product(LEVELS, ROUTES)}
    for gap, skew, distractor in product((0, 1), repeat=3):
        index = MiniIndex(documents(gap, skew, distractor))
        for (level, route), bodies in cells.items():
            ranked = [(r, fuse(cfg, {r: index.search(body)})) for r, body in bodies.items()]
            pool = [h["_id"] for h in _merge(ranked, POOL)]
            final = pool[:K]
            if set(pool) & {"U", "W"}:
                raise RuntimeError("권한 또는 설비 필터 위반")
            def complete(ids):
                return int("B1" in ids and bool({"A1", "A2"}.intersection(ids)))
            yield dict(gap=gap, skew=skew, distractor=distractor, level=level, route=route,
                       searches=len(bodies), pool_k=POOL, k=K, candidates=" ".join(pool),
                       ranked=" ".join(final), pool_hit=complete(pool), hit=complete(final),
                       conflict=int("X" in final))


def summarize(rows):
    for level, route in product(LEVELS, ROUTES):
        subset = [r for r in rows if r["level"] == level and r["route"] == route]
        yield dict(level=level, route=route, n=len(subset),
                   **{key: sum(r[key] for r in subset) for key in ("pool_hit", "hit", "conflict")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(run())
    args.out.mkdir(parents=True, exist_ok=False)
    for name, table in (("results", rows), ("summary", list(summarize(rows)))):
        with (args.out / f"{name}.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    print(f"MiniIndex 합성 실험 {len(rows)}행 · {args.out}")


if __name__ == "__main__":
    main()
