import unittest

from gemma_es.demo import ACL, example_config
from pilot import factorial as fx


class FactorialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(fx.run())

    def test_fixed_groups_and_access(self):
        cfg = example_config()
        for level in fx.LEVELS:
            single = list(fx.requests(cfg, level, "combined").values())
            split = list(fx.requests(cfg, level, "split").values())
            self.assertEqual([b["size"] for b in single], [4])
            self.assertEqual([b["size"] for b in split], [2, 2])
            for body in single + split:
                self.assertEqual(body["query"]["bool"]["filter"], ACL)
            combined = single[0]["query"]["bool"]["must"][0]["bool"]
            self.assertEqual(combined["minimum_should_match"], 1)
            self.assertEqual(combined["should"], [b["query"]["bool"]["must"][0] for b in split])

    def test_exact_pairing_without_leaks(self):
        self.assertEqual(len(self.rows), 48)
        groups = {}
        for r in self.rows:
            key = r["gap"], r["skew"], r["distractor"], r["level"]
            docs = set(r["candidates"].split())
            self.assertFalse(docs.intersection({"U", "W"}))
            groups.setdefault(key, {})[r["route"]] = docs
        self.assertEqual(len(groups), 24)
        for pair in groups.values():
            self.assertEqual(pair["combined"], pair["split"])

    def test_strict_and_relaxed_fail_differently(self):
        for row in self.rows:
            self.assertEqual(row["pool_hit"], int(row["level"] != "strict" or not row["gap"]))
            if row["route"] == "split":
                self.assertEqual(row["conflict"], int(row["level"] == "relaxed" and row["distractor"]))
                self.assertEqual(row["hit"], row["pool_hit"] * (1 - row["conflict"]))
            if row["level"] == "balanced":
                self.assertEqual(row["hit"], int(row["route"] == "split" or not row["skew"]))

    def test_reproducible_counts(self):
        self.assertEqual(self.rows, list(fx.run()))
        summary = list(fx.summarize(self.rows))
        self.assertEqual([(r["n"], r["hit"]) for r in summary],
                         [(8, 2), (8, 4), (8, 4), (8, 8), (8, 2), (8, 4)])
