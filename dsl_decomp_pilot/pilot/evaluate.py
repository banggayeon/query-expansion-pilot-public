"""Evaluate answerable queries against alternative sets of original document IDs."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median


COSTS = ("latency_ms", "llm_calls", "searches", "input_tokens", "embedding_calls")
SLOTS = ("requested_slots", "returned_slots")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def records(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for i, line in enumerate(stream, 1):
            if line.strip():
                where = f"{path}:{i}"
                try:
                    obj = json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{where} JSON 오류: {exc}") from exc
                require(isinstance(obj, dict), f"{where} 객체 필요")
                yield obj, where


def valid_id(value):
    return (isinstance(value, str) and bool(value) and value == value.strip()
            and value.isprintable())


def ids(values, where):
    require(isinstance(values, list) and all(map(valid_id, values)),
            f"{where} 문자열 ID 배열 필요 (빈 ID와 양끝 공백 금지)")
    require(len(values) == len(set(values)), f"{where} 원문 ID 중복")
    return frozenset(values)


def load_gold(path, k):
    gold = {}
    for row, where in records(path):
        qid, group, sets = map(row.get, ("qid", "group", "sets"))
        require(valid_id(qid) and qid not in gold, f"{where} qid 누락 또는 중복")
        require(valid_id(group) and group != "__ALL__", f"{where} group 오류")
        require(isinstance(sets, list) and sets, f"{where} 무답 문항은 별도 평가")
        sets = [ids(s, where) for s in sets]
        require(all(sets), f"{where} 빈 근거 집합")
        require(min(map(len, sets)) <= k, f"{where} 모든 근거 집합이 k보다 큼")
        require(not any(a <= b for i, a in enumerate(sets)
                        for j, b in enumerate(sets) if i != j),
                f"{where} 중복 집합 또는 다른 충분 집합을 포함한 비최소 집합")
        conflicts = ids(row["conflicts"], where) if "conflicts" in row else None
        require(not any(s.intersection(conflicts or ()) for s in sets),
                f"{where} 근거와 충돌 문서의 ID가 겹침")
        gold[qid] = (group, sets, conflicts)
    require(gold, "평가 문항 없음")
    return gold


def _contract(path, pool_k, k, gold_path):
    # 기존 python pilot/evaluate.py 호출에서도 같은 검증기를 사용한다.
    if not __package__:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pilot.run_contract import validate, file_hash
    path = Path(path)
    root = path.parent.parent
    manifest = validate(root, pool_k, k)
    require(path.name == "runs.jsonl" and path.parent.name in manifest["modes"],
            "v3 결과는 원래 실행 폴더에서 채점하세요.")
    if manifest.get("gold_sha256"):
        require(gold_path is not None and file_hash(gold_path) == manifest["gold_sha256"],
                "사전 등록한 정답 파일이 필요합니다.")


def evaluate(gold, path, baseline, pool_k, k, *, gold_path=None):
    entries = list(records(path))
    if (any("controlled_version" in row for row, _ in entries)
            or (Path(path).parent.name in ("bm25", "hybrid") and
                (Path(path).parent.parent / "MANIFEST.json").exists())):
        _contract(path, pool_k, k, gold_path)
        if gold_path is not None:
            require(load_gold(gold_path, k) == gold, "정답 파일과 평가 입력이 다릅니다.")
    return _evaluate_rows(gold, entries, baseline, pool_k, k)


def _evaluate_rows(gold, entries, baseline, pool_k, k):
    scored = {}
    for row, where in entries:
        qid, system = row.get("qid"), row.get("system")
        require(valid_id(qid) and qid in gold, f"{where} 알 수 없는 qid {qid}")
        require(valid_id(system), f"{where} system 누락")
        system_rows = scored.setdefault(system, {})
        require(qid not in system_rows, f"{where} system + qid 중복")
        group, sets, conflicts = gold[qid]
        pool = ids(row.get("candidates"), where)
        final = ids(row.get("ranked"), where)
        require(len(pool) <= pool_k and len(final) <= k, f"{where} 평가 예산 초과")
        require(final <= pool, f"{where} 후보에 없는 최종 문서")
        if any(field in row for field in SLOTS):
            requested, returned = (row.get(field) for field in SLOTS)
            require(type(requested) is int and type(returned) is int
                    and len(pool) <= returned <= requested <= pool_k,
                    f"{where} 슬롯 수 오류: 정수로 후보 수 <= returned_slots "
                    f"<= requested_slots <= {pool_k} 필요")
        minimum = min((len(s) for s in sets if s <= pool), default=None)
        pool_hit = int(minimum is not None)
        hit = int(any(s <= final for s in sets))
        if hit:
            miss = "none"
        elif minimum is None:
            miss = "candidate"
        elif minimum > k:
            miss = "budget"
        else:
            miss = "ranking"
        ranks = {doc: n for n, doc in enumerate(row["ranked"], 1)}
        finish = min((max(ranks[d] for d in s) for s in sets if s <= final), default=None)
        item = dict(system=system, group=group, qid=qid, pool_hit=pool_hit, hit=hit,
                    feasible_pool_hit=int(minimum is not None and minimum <= k),
                    first_complete_rank=finish, reciprocal_complete=1 / finish if finish else 0,
                    complete_early=int(finish is not None and finish <= min(3, k)),
                    coverage=max(len(s & final) / len(s) for s in sets),
                    miss=miss, min_pool_set_size=minimum,
                    conflict_labeled=int(conflicts is not None),
                    conflict=None if conflicts is None or not final else
                    int(bool(conflicts.intersection(row["ranked"][:min(3, k)]))),
                    n_candidates=len(pool), n_ranked=len(final))
        for key, allowed in (("status", ("raw", "ok", "partial", "fallback_raw", "fallback")),
                             ("check_status", ("incomplete", "reviewed", "not_run"))):
            if key in row:
                require(row[key] in allowed, f"{where} 잘못된 상태 {key}={row[key]!r}")
            item[key] = row.get(key)
        for field in SLOTS:
            item[field] = row.get(field)
        for field in COSTS:
            if field in row:
                value = row[field]
                require((type(value) is int or
                         (field == "latency_ms" and type(value) is float and math.isfinite(value)))
                        and value >= 0, f"{where} 비용 값 오류 {field}")
            item[field] = row.get(field)
        system_rows[qid] = item
    require(baseline in scored, f"기준 시스템 없음: {baseline}")
    for name, data in scored.items():
        missing = set(gold) - set(data)
        require(not missing, f"{name} 결과 누락: {sorted(missing)}")
    for data in scored.values():
        for qid, item in data.items():
            item["delta"] = item["hit"] - scored[baseline][qid]["hit"]
    return [data[qid] for data in scored.values() for qid in gold]


def summaries(rows, pool_k, k):
    buckets = {}
    for row in rows:
        for group in ("__ALL__", row["group"]):
            buckets.setdefault((group, row["system"]), []).append(row)
    for (group, system), data in sorted(buckets.items()):
        stats = dict(group=group, system=system, n=len(data))
        for field, label in [("pool_hit", f"pool_hit@{pool_k}"), ("hit", f"hit@{k}"),
                             ("coverage", f"coverage@{k}")]:
            stats[label] = mean(r[field] for r in data)
        stats["feasible_pool_hit"] = mean(r["feasible_pool_hit"] for r in data)
        stats[f"complete@{min(3,k)}"] = mean(r["complete_early"] for r in data)
        stats[f"mean_reciprocal_complete@{k}"] = mean(r["reciprocal_complete"] for r in data)
        for d, label in ((1, "wins"), (-1, "losses"), (0, "ties")):
            stats[label] = sum(r["delta"] == d for r in data)
        for reason in ("candidate", "budget", "ranking"):
            stats[reason + "_miss"] = sum(r["miss"] == reason for r in data)
        stats["n_status_logged"] = sum(r["status"] is not None for r in data)
        stats["n_fallback"] = sum(r["status"] in ("fallback_raw","fallback") for r in data)
        stats["n_partial"] = sum(r["status"] == "partial" for r in data)
        stats["n_check_incomplete"] = sum(r["check_status"] == "incomplete" for r in data)
        depth = min(3, k)
        stats["empty_rate"] = mean(r["n_ranked"] == 0 for r in data)
        stats[f"filled@{depth}"] = mean(r["n_ranked"] >= depth for r in data)
        judged = [r for r in data if r["conflict"] is not None]
        full = [r for r in judged if r["n_ranked"] >= depth]
        stats["n_conflict_labeled"] = sum(r["conflict_labeled"] for r in data)
        stats["n_conflict_nonempty"] = len(judged)
        stats[f"conflict@{depth}"] = mean(r["conflict"] for r in judged) if judged else None
        stats["n_conflict_full"] = len(full)
        stats[f"conflict_full@{depth}"] = mean(r["conflict"] for r in full) if full else None
        stats["n_slots_logged"] = sum(r["requested_slots"] is not None for r in data)
        for field in COSTS + SLOTS:
            values = [r[field] for r in data]
            stats["mean_" + field] = mean(values) if None not in values else None
            if field == "latency_ms":
                stats["median_latency_ms"] = median(values) if None not in values else None
                stats["p95_latency_ms"] = (sorted(values)[math.ceil(len(values) * .95) - 1]
                                           if None not in values else None)
        yield stats


def save_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--pool-k", type=int, default=40)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", type=Path, help="새 결과 폴더 (생략하면 화면에만 표시)")
    args = parser.parse_args()
    try:
        require(0 < args.k <= args.pool_k, "0 < k <= pool-k 필요")
        gold = load_gold(args.gold, args.k)
        details = evaluate(gold, args.runs, args.baseline, args.pool_k, args.k, gold_path=args.gold)
        summary = list(summaries(details, args.pool_k, args.k))
        if args.out:
            args.out.mkdir(parents=True, exist_ok=False)
            save_csv(args.out / "summary.csv", summary)
            save_csv(args.out / "per_query.csv", details)
        print(f"baseline={args.baseline}")
        print("\t".join(summary[0]))
        for row in summary:
            print("\t".join("-" if v is None else
                            (f"{v:.4f}" if isinstance(v, float) else str(v))
                            for v in row.values()))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
