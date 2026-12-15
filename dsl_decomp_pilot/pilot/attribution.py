"""Attribute observed evidence membership in one validated controlled run."""
from collections import defaultdict

from .evaluate import save_csv


def _hit(sets, docs):
    return int(any(s <= docs for s in sets))


def _score(gold_row, row, trace, raw, k):
    group, sets, conflicts = gold_row
    final, pool = set(row["ranked"]), set(row["candidates"])
    raw_final, raw_pool = set(raw["ranked"]), set(raw["candidates"])
    lex, dense = set(trace["lexical_ids"]), set(trace["dense_ids"])
    lex_top = set(trace["lexical_ids"][:k])
    used = trace["dense_shared"]
    hit, raw_hit = _hit(sets, final), _hit(sets, raw_final)
    pool_hit, raw_pool_hit = _hit(sets, pool), _hit(sets, raw_pool)
    feasible = int(any(s <= pool and len(s) <= k for s in sets))
    lex_hit, lex_top_hit = _hit(sets, lex), _hit(sets, lex_top)
    dense_hit = _hit(sets, dense)
    labeled = conflicts is not None
    bad = conflicts or frozenset()
    conflict, raw_conflict = int(bool(final & bad)), int(bool(raw_final & bad))
    strict, raw_strict = hit * (1 - conflict), raw_hit * (1 - raw_conflict)
    # A missing dense path or missing conflict annotations are not negative observations.
    return dict(
        qid=row["qid"], group=group, system=row["system"], mode=trace["mode"], k=k,
        status=row["status"], plan_failed=int(trace["plan_failure"] is not None),
        partial=int(row["status"] == "partial"), route_error=int(bool(trace["issues"])),
        empty=int(not final), raw_empty=int(not raw_final),
        raw_hit=raw_hit, hit=hit, gain=int(hit > raw_hit), loss=int(hit < raw_hit),
        raw_pool_hit=raw_pool_hit, pool_hit=pool_hit, pool_gain=int(pool_hit > raw_pool_hit),
        pool_loss=int(pool_hit < raw_pool_hit), candidate_miss=1-pool_hit,
        budget_miss=pool_hit-feasible, ranking_miss=feasible-hit,
        labeled=int(labeled), raw_conflict=raw_conflict if labeled else None,
        conflict=conflict if labeled else None,
        conflict_added=int(conflict > raw_conflict) if labeled else None,
        conflict_removed=int(conflict < raw_conflict) if labeled else None,
        conflict_to_empty=int(raw_conflict and not final) if labeled else None,
        raw_strict=raw_strict if labeled else None, strict=strict if labeled else None,
        strict_gain=int(strict > raw_strict) if labeled else None,
        strict_loss=int(strict < raw_strict) if labeled else None,
        lex_pool_hit=lex_hit, lex_top_hit=lex_top_hit, dense_used=int(used),
        dense_labeled=int(used and labeled), dense_pool_hit=dense_hit if used else None,
        dense_top_hit=_hit(sets, set(trace["dense_ids"][:k])) if used else None,
        union_pool_hit=_hit(sets, lex | dense) if used else None,
        union_only=int(pool_hit and not lex_hit and not dense_hit) if used else None,
        dense_rescue=int(hit and not lex_hit) if used else None,
        fusion_gain=int(hit and not lex_top_hit) if used else None,
        fusion_loss=int(lex_top_hit and not hit) if used else None,
        fusion_new_conflict=int(bool((final - lex_top) & bad)) if used and labeled else None,
        dense_only_conflict=int(bool((final - lex) & bad)) if used and labeled else None,
    )


def _routes(gold_row, row, trace):
    _, sets, _ = gold_row
    support = frozenset().union(*sets)
    routes = dict(trace["route_ids"])
    if trace["dense_shared"]:
        routes["dense:0"] = trace["dense_ids"]
    owners = {key: key for key in routes}
    owners.update(trace["reused"])
    for name, owner in sorted(owners.items()):
        ids = set(routes[owner])
        ranks = [i for i, doc in enumerate(row["ranked"], 1) if doc in ids]
        selected = ids.intersection(row["ranked"])
        yield dict(
            qid=row["qid"], system=row["system"], mode=trace["mode"], route=name,
            physical_route=owner, reused=int(name != owner), error=int(owner in trace["issues"]),
            returned=len(ids), selected=len(selected), selected_support=len(selected & support),
            final_ranks=" ".join(map(str, ranks)), missing_at_k=int(not selected),
        )


def _aggregate(details):
    buckets = defaultdict(list)
    for item in details:
        for group in ("__ALL__", item["group"]):
            buckets[group, item["system"]].append(item)
    for (group, system), data in sorted(buckets.items()):
        result = dict(group=group, system=system, mode=data[0]["mode"], k=data[0]["k"], n=len(data))
        for key in data[0]:
            if key in ("group", "system", "mode", "k", "qid", "status"):
                continue
            values = [r[key] for r in data if r[key] is not None]
            result[key] = sum(values) if values else None
        yield result


def write_attribution(gold, rows, traces, k, out):
    """Write counts and per-query comparisons after the run contract has passed."""
    raw = {r["qid"]: r for r in rows if r["system"] == "raw"}
    diagnostics = {(t["qid"], t["system"]): t for t in traces}
    details, routes = [], []
    for row in sorted(rows, key=lambda r: (r["qid"], r["system"])):
        qid = row["qid"]
        trace = diagnostics[qid, row["system"]]
        details.append(_score(gold[qid], row, trace, raw[qid], k))
        routes.extend(_routes(gold[qid], row, trace))
    save_csv(out / "attribution.csv", details)
    save_csv(out / "attribution_summary.csv", list(_aggregate(details)))
    save_csv(out / "route_contributions.csv", routes)
