"""CSV의 엄격 판정과 근거 확보·오답 혼입을 분리해서 다시 집계한다."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

from .experiment import INPUT, passed


def load(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def summarize(folder):
    cases = {c["id"]: c for c in map(json.loads, INPUT.read_text(encoding="utf-8").splitlines())}
    rows = load(folder / "results.csv")
    if len(rows) != len(cases) or set(cases) != {r["id"] for r in rows}:
        raise ValueError("결과 ID 누락 또는 중복")
    groups = defaultdict(Counter)
    failures = defaultdict(list)
    for r in rows:
        groups[r["group"]][r["status"]] += 1
        if r["status"] == "FAIL":
            failures[r["cause"]].append(r["id"])
    print("유형 | PASS | FAIL | UNRUN")
    for name, counts in groups.items():
        print(name, *(counts[k] for k in ("PASS", "FAIL", "UNRUN")), sep=" | ")
    for name, ids in failures.items():
        print(name, len(ids), *ids)
    samples = {"검토 전후": [r for r in rows if r["baseline"] == "before"],
               "기본 검색 실험": [r for r in rows if r["baseline"] == "raw"]}
    extra = folder / "es_transfer.csv"
    if extra.exists() and any(r["engine"] == "ES" for r in rows):
        samples["ES 표준 분석기"] = load(extra) + [r for r in rows if r["id"].startswith("E")]
    for name, sample in samples.items():
        print(name, len(sample), "개선", sum(r["delta"] == "1" for r in sample),
              "퇴행", sum(r["delta"] == "-1" for r in sample))
        for field in ("raw", "hits"):
            complete = conflicts = success = 0
            for r in sample:
                c, ids = cases[r["id"]], set(json.loads(r[field]))
                complete += any(set(s) <= ids for s in c["sets"])
                conflicts += bool(ids.intersection(c["conflicts"]))
                success += passed(c, ids)
            print(field, "근거 확보", complete, "오답 포함", conflicts, "엄격 성공", success)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]) if len(sys.argv) > 1 else INPUT.parent)
