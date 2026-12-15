import csv
from pathlib import Path
import tempfile
import unittest

from .attribution import write_attribution


class AttributionTest(unittest.TestCase):
    def setUp(self):
        self.gold = {}
        self.rows, self.traces = [], []

    def add(self, qid, system, lexical, ranked=None, dense=None, *, failed=False,
            routes=None, reused=None, issues=None):
        if ranked is None:
            ranked = lexical
        self.rows.append(dict(qid=qid, system=system, candidates=list(ranked),
                              ranked=list(ranked[:2]), status="partial" if failed or issues
                              else "raw" if system == "raw" else "ok"))
        if routes is None:
            routes = {} if failed else {"bm25:0" if system == "raw" else "bm25:1": list(lexical)}
        self.traces.append(dict(qid=qid, system=system, mode=self.mode,
                                lexical_ids=list(lexical), dense_ids=list(dense or []),
                                dense_shared=dense is not None, plan_failure="PlanError" if failed else None,
                                issues=issues or {}, route_ids=routes, reused=reused or {}))

    def reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_attribution(self.gold, self.rows, self.traces[::-1], 2, out)

            def read(name):
                with (out / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
                    return list(csv.DictReader(stream))
            return ({(r["qid"], r["system"]): r for r in read("attribution")},
                    {(r["group"], r["system"]): r for r in read("attribution_summary")},
                    {(r["qid"], r["system"], r["route"]): r for r in read("route_contributions")})

    def test_joint_evidence_missing_goal_and_reuse(self):
        self.mode = "hybrid"
        self.gold["q"] = ("g", [frozenset("ab")], frozenset("x"))
        self.add("q", "planned", "ax", "abx", "b", routes={"bm25:1": ["a"], "bm25:2": ["x"]},
                 reused={"bm25:3": "bm25:1"})
        self.add("q", "raw", "x", "xb", "b")
        detail, summary, routes = self.reports()
        d = detail["q", "planned"]
        for key in ("union_only", "union_pool_hit", "gain", "strict", "strict_gain", "pool_gain",
                    "conflict_removed", "dense_rescue", "fusion_gain"):
            self.assertEqual(d[key], "1", key)
        self.assertEqual(d["dense_pool_hit"], "0")
        self.assertEqual(d["lex_pool_hit"], "0")
        self.assertEqual(routes["q", "planned", "bm25:2"]["missing_at_k"], "1")
        alias = routes["q", "planned", "bm25:3"]
        self.assertEqual((alias["reused"], alias["physical_route"], alias["final_ranks"]),
                         ("1", "bm25:1", "1"))
        self.assertEqual(routes["q", "planned", "dense:0"]["final_ranks"], "2")
        self.assertEqual(summary["__ALL__", "planned"]["dense_rescue"], "1")

    def test_rank_loss_and_conflict_injected_by_dense(self):
        self.mode = "hybrid"
        self.gold["q"] = ("g", [frozenset("ab")], frozenset("x"))
        self.add("q", "raw", "ab", "abx", "ax")
        self.add("q", "single", "ba", "axb", "ax")
        detail, _, _ = self.reports()
        d = detail["q", "single"]
        for key in ("loss", "strict_loss", "ranking_miss", "fusion_loss",
                    "fusion_new_conflict", "dense_only_conflict", "conflict_added"):
            self.assertEqual(d[key], "1", key)
        self.assertEqual(d["candidate_miss"], "0")

    def test_dense_only_and_reranking_gain_are_distinct(self):
        self.mode = "hybrid"
        self.gold["q"] = ("g", [frozenset("b")], None)
        self.add("q", "raw", "xyb", "bxy", "b")
        self.add("q", "single", "", "b", "b", routes={"bm25:1": []})
        detail, summary, _ = self.reports()
        self.assertEqual(detail["q", "raw"]["fusion_gain"], "1")
        self.assertEqual(detail["q", "raw"]["dense_rescue"], "0")
        self.assertEqual(detail["q", "single"]["dense_rescue"], "1")
        self.assertEqual(detail["q", "single"]["union_only"], "0")
        for key in ("strict", "conflict", "dense_only_conflict"):
            self.assertEqual(summary["__ALL__", "single"][key], "")

    def test_failure_and_unknown_labels(self):
        self.mode = "bm25"
        self.gold["q"] = ("g", [frozenset("a")], frozenset("x"))
        self.gold["r"] = ("h", [frozenset("a"), frozenset("bcd")], None)
        self.add("q", "direct", "", failed=True)
        self.add("q", "raw", "ax")
        self.add("r", "direct", "bcd")
        self.add("r", "raw", "a")
        detail, summary, _ = self.reports()
        self.assertEqual(detail["r", "direct"]["budget_miss"], "1")
        self.assertEqual(detail["r", "direct"]["strict"], "")
        self.assertEqual(detail["q", "direct"]["strict"], "0")
        stats = summary["__ALL__", "direct"]
        for key in ("labeled", "conflict_to_empty", "empty", "plan_failed",
                    "partial", "candidate_miss", "budget_miss"):
            self.assertEqual(stats[key], "1", key)
        self.assertEqual(stats["loss"], "2")
        self.assertEqual(stats["dense_rescue"], "")
        self.assertEqual(summary["h", "direct"]["conflict"], "")

    def test_error_is_not_empty_dense(self):
        self.mode = "hybrid"
        self.gold["q"] = ("g", [frozenset("a")], frozenset())
        self.add("q", "raw", "", dense=[])
        self.add("q", "single", "", issues={"bm25:1": "TimeoutError"})
        detail, _, routes = self.reports()
        self.assertEqual(detail["q", "raw"]["dense_pool_hit"], "0")
        self.assertEqual(detail["q", "single"]["dense_pool_hit"], "")
        self.assertEqual(routes["q", "single", "bm25:1"]["error"], "1")


if __name__ == "__main__":
    unittest.main()
