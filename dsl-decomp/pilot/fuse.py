"""Replay split-budget retrieval from two ranked per-query parent-document lists."""
import argparse
import json
import math
from pathlib import Path

if __package__:
    from .evaluate import records, require, valid_id, ids
else:
    from evaluate import records, require, valid_id, ids


def read_list(items, where):
    require(isinstance(items, list), f"{where} 점수 배열 필요")
    for pair in items:
        require(isinstance(pair, list) and len(pair) == 2, f"{where} [문서 ID, 점수] 필요")
        require(type(pair[1]) in (float, int) and math.isfinite(pair[1]),
                f"{where} 유한 점수 필요")
    ids([p[0] for p in items], where)
    require(all(a[1] >= b[1] for a, b in zip(items, items[1:])),
            f"{where} 높은 점수부터 정렬 필요")
    return items


def combine(left, right, cap=40, k=10, c=60, *, legacy_rrf_ties=False):
    """Only the first cap/2 items from each source may participate in fusion."""
    def make(name, seq):
        return dict(system=name, candidates=seq, ranked=seq[:k])

    require(cap > 0 and cap % 2 == 0 and 0 < k <= cap // 2 and c >= 0, "예산·상수 오류")
    m = cap // 2
    a, b = left[:m], right[:m]
    scores = {}
    for part in (a, b):
        if not part:
            continue
        high, low = part[0][1], part[-1][1]
        for rank, (doc, value) in enumerate(part, start=1):
            # Give a constant-score list a uniform presence bonus. Missing -> 0.
            norm = (value - low) / (high - low) if high > low else 1.0
            pair = scores.setdefault(doc, [0.0, 0.0])
            pair[0] += 1.0 / (c + rank)
            pair[1] += 0.5 * norm
    lrank = {d: i for i, (d, _) in enumerate(a)}
    rrank = {d: i for i, (d, _) in enumerate(b)}
    def sort_by(index):
        if index == 0 and not legacy_rrf_ties:
            # Match gemma_es/fusion.py for one equal-weight list per family.
            return sorted(scores, key=lambda d: (-scores[d][0],
                          min(lrank.get(d, cap), rrank.get(d, cap)), *d.partition("/")[::2]))
        return sorted(scores, key=lambda d: (-scores[d][index], lrank.get(d, cap),
                                              rrank.get(d, cap), d))
    return [make("bm25", [d for d, _ in left[:cap]]),
            make("dense", [d for d, _ in right[:cap]]),
            make("bm25_half", list(lrank)),
            make("dense_half", list(rrank)),
            make("rrf", sort_by(0)), make("minmax", sort_by(1))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pool-k", type=int, default=40)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--c", type=int, default=60)
    p.add_argument("--legacy-rrf-ties", action="store_true",
                   help="기존 오프라인 실험의 BM25 우선 동점 처리")
    args = p.parse_args()
    seen = set()
    output = []
    try:
        for obj, where in records(args.scores):
            qid = obj.get("qid")
            require(valid_id(qid) and qid not in seen, f"{where} qid 누락 또는 중복")
            seen.add(qid)
            a = read_list(obj.get("bm25"), where + " bm25")
            b = read_list(obj.get("dense"), where + " dense")
            for result in combine(a, b, args.pool_k, args.k, args.c, legacy_rrf_ties=args.legacy_rrf_ties):
                output.append(json.dumps({"qid": qid, **result}, ensure_ascii=False))
        require(seen, "빈 입력")
        with args.out.open("x", encoding="utf-8") as f:
            f.write("\n".join(output) + "\n")
    except (ValueError, OSError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
