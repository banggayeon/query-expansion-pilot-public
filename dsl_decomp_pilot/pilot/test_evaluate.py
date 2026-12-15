import json
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .evaluate import evaluate, load_gold, summaries
else:
    from evaluate import evaluate, load_gold, summaries


HERE = Path(__file__).resolve().parent


class EvalTest(unittest.TestCase):
    def setUp(self):
        self.gold = load_gold(HERE / "gold.jsonl", 10)
        self.rows = [json.loads(line) for line in
                     (HERE / "runs.jsonl").read_text(encoding="utf-8").splitlines()]

    def score(self, k=10):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            path = Path(tmp) / "runs.jsonl"
            path.write_text("\n".join(map(json.dumps, self.rows)), encoding="utf-8")
            return evaluate(self.gold, path, "current", 40, k)

    def test_budget_miss_vs_ranking(self):
        self.gold = {"q": ("g", [frozenset("ab"), frozenset("cde")], frozenset("x"))}
        self.rows = [
            dict(qid="q", system="current", candidates=list("cde"), ranked=list("cd")),
            dict(qid="q", system="alt", candidates=list("cdeab"), ranked=list("cd")),
        ]
        rows = self.score(k=2)
        a, b = rows
        self.assertEqual((a["pool_hit"], a["hit"], a["min_pool_set_size"], a["miss"]),
                         (1, 0, 3, "budget"))
        self.assertEqual((b["min_pool_set_size"], b["miss"]), (2, "ranking"))
        for r in summaries(rows, 40, 2):
            self.assertEqual(r["budget_miss"], int(r["system"] == "current"))
            self.assertEqual(r["ranking_miss"], int(r["system"] == "alt"))
            self.assertEqual(r["filled@2"], 1)
            self.assertEqual(r["conflict_full@2"], 0)

    def test_empty_and_short_lists(self):
        self.rows[0].update(candidates=[], ranked=[])
        rows = self.score()
        self.assertIsNone(rows[0]["conflict"])
        self.assertEqual(rows[0]["conflict_labeled"], 1)
        by_key = {(r["group"], r["system"]): r for r in summaries(rows, 40, 10)}
        row = by_key["__ALL__", "current"]
        self.assertEqual((row["empty_rate"], row["filled@3"]), (.25, .25))
        self.assertEqual((row["n_conflict_labeled"], row["n_conflict_nonempty"],
                          row["n_conflict_full"]), (3, 2, 1))
        self.assertEqual((row["conflict@3"], row["conflict_full@3"]), (.5, 1))
        self.assertIsNone(by_key["표기", "current"]["conflict_full@3"])
        self.rows[6].update(candidates=[], ranked=[])
        row = next(r for r in summaries(self.score(), 40, 10)
                   if r["group"] == "표기" and r["system"] == "current")
        self.assertEqual(row["empty_rate"], 1)
        self.assertIsNone(row["conflict@3"])
        self.assertIsNone(row["conflict_full@3"])

    def test_slots(self):
        for requested, returned in [(41, 2), (3, 4), (2, 1), (2, -1), (2, 2.0),
                                    (True, 2), (2, None), (None, 2)]:
            with self.subTest(requested=requested, returned=returned):
                self.rows[0].update(requested_slots=requested, returned_slots=returned)
                with self.assertRaisesRegex(ValueError, "슬롯"):
                    self.score()
        for field in ("requested_slots", "returned_slots"):
            self.rows[0].update(requested_slots=4, returned_slots=3)
            self.rows[0].pop(field)
            with self.assertRaisesRegex(ValueError, "슬롯"):
                self.score()
        for row in self.rows:
            row.update(requested_slots=40, returned_slots=len(row["candidates"]) + 1)
        self.rows[1].pop("requested_slots")
        self.rows[1].pop("returned_slots")
        all_rows = {r["system"]: r for r in summaries(self.score(), 40, 10)
                    if r["group"] == "__ALL__"}
        self.assertEqual(all_rows["current"]["mean_requested_slots"], 40)
        self.assertEqual(all_rows["current"]["mean_returned_slots"], 3.25)
        self.assertEqual(all_rows["trial"]["n_slots_logged"], 3)
        self.assertIsNone(all_rows["trial"]["mean_requested_slots"])

    def test_sets_and_misses(self):
        rows = {(r["system"], r["qid"]): r for r in self.score()}
        self.assertEqual(rows["current", "q1"]["hit"], 1)
        self.assertEqual(rows["current", "q1"]["conflict"], 1)
        self.assertEqual(rows["current", "q2"]["miss"], "candidate")
        self.assertAlmostEqual(rows["current", "q2"]["coverage"], 2 / 3)
        self.assertEqual(rows["trial", "q2"]["hit"], 1)
        self.assertEqual(rows["trial", "q3"]["miss"], "ranking")
        self.assertIsNone(rows["trial", "q3"]["conflict"])

    def test_paired_and_optional_fields(self):
        self.rows[1].pop("searches")
        counts = {(r["group"], r["system"]): r for r in summaries(self.score(), 40, 10)}
        row = counts["__ALL__", "trial"]
        self.assertEqual(row["pool_hit@40"], 1)
        self.assertEqual(row["hit@10"], 0.5)
        self.assertEqual((row["wins"], row["losses"], row["ties"]), (1, 1, 2))
        self.assertEqual(row["n_conflict_labeled"], 3)
        self.assertEqual(row["p95_latency_ms"], 110)
        self.assertEqual(row["median_latency_ms"], 93.0)
        self.assertIsNone(row["mean_input_tokens"])
        self.assertIsNone(row["mean_searches"])
        self.assertEqual(counts["연결", "trial"]["losses"], 1)

    def test_budget_subset_duplicate(self):
        for field, value in (("ranked", ["absent"]), ("ranked", ["a2", "a2"]),
                             ("candidates", [str(i) for i in range(41)]),
                             ("searches", -1)):
            original = self.rows[0][field]
            self.rows[0][field] = value
            with self.assertRaises(ValueError):
                self.score()
            self.rows[0][field] = original

    def test_missing_run(self):
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "누락"):
            self.score()

    def test_bad_gold(self):
        with self.assertRaisesRegex(ValueError, "모든 근거"):
            load_gold(HERE / "gold.jsonl", 2)
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            path = Path(tmp) / "gold.jsonl"
            for sets in ([], [[]], [["a"], ["a", "b"]], [["a", "a"]], [["x"]]):
                row = dict(qid="q", group="g", sets=sets, conflicts=["x"])
                path.write_text(json.dumps(row), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_gold(path, 10)


if __name__ == "__main__":
    unittest.main()
