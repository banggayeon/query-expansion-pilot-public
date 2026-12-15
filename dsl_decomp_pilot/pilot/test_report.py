from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from gemma_es.demo import ACL, REF, example_config
from gemma_es.config import ROOT
from pilot.controlled import run_comparison
from pilot.evaluate import evaluate, load_gold
from pilot.report import build
from pilot.run_contract import file_hash
from run_pilot import allocate, fixtures


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "run"
        self.out = self.root.parent / "report"
        self.gold = ROOT / "examples/pilot_gold.jsonl"
        self.args = SimpleNamespace(demo=True, mode="hybrid", out=self.root, pool_k=40,
                                    k=10, audit_plans=True, gold_sha256=file_hash(self.gold))

    def launch(self):
        with redirect_stdout(StringIO()):
            run_comparison(dict(example_config(), window=50), list(fixtures(with_single=True)),
                           REF, ACL, self.args, allocate)

    def test_real_demo(self):
        self.launch()
        meta = build(self.root, self.gold, self.out)
        self.assertEqual(meta["physical_calls"], dict(chat=9, embed=3, search=29))
        self.assertTrue(meta["gold_predeclared"])
        self.assertEqual(meta["gold_sha256"], file_hash(self.gold))
        self.assertIn("합성 데모", (self.out/"REPORT.md").read_text(encoding="utf-8"))
        with (self.out/"hybrid"/"attribution.csv").open(encoding="utf-8-sig") as f:
            compare = [r for r in csv.DictReader(f) if r["qid"] == "compare"]
        self.assertEqual(len(compare), 4)
        self.assertTrue(all(r["dense_rescue"] == "1" for r in compare))
        with (self.out/"bm25"/"pairs.csv").open(encoding="utf-8-sig") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 6)
        with self.assertRaises(ValueError):
            build(self.root, self.gold, self.out)

    def test_local_review_removes_acl(self):
        self.launch()
        raw = (self.root/"bm25"/"diagnostics.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("tenant", raw)
        self.assertNotIn("_source", raw)
        self.assertNotIn("demo/N7", raw)
        for d in map(json.loads, raw.splitlines()):
            self.assertTrue(d["review"]["dsl"])
            if d["system"] == "single" and d["qid"] == "constraints":
                self.assertIn("equipment_id", json.dumps(d["review"]["dsl"]))

    def test_reject_incompatible_input(self):
        self.launch()
        changed = self.root.parent/"other.jsonl"
        changed.write_bytes(self.gold.read_bytes()+b"\n")
        with self.assertRaises(ValueError):
            build(self.root, changed, self.out)
        gold = load_gold(self.gold, 10)
        path = self.root/"bm25"/"runs.jsonl"
        with self.assertRaises(ValueError):
            evaluate(gold, path, "single", 100, 20, gold_path=self.gold)
        with self.assertRaises(ValueError):
            evaluate(gold, path, "single", 40, 10, gold_path=changed)
        self.assertEqual(len(evaluate(gold, path, "raw", 40, 10, gold_path=self.gold)), 12)
        (self.root/"hybrid"/"diagnostics.jsonl").unlink()
        with self.assertRaises(ValueError):
            build(self.root, self.gold, self.out)
        with self.assertRaises(ValueError):
            evaluate(gold, path, "raw", 40, 10, gold_path=self.gold)
        self.assertFalse(self.out.exists())

    def test_bm25_only(self):
        self.args.mode = "bm25"
        self.args.audit_plans = False
        self.args.gold_sha256 = None
        self.launch()
        meta = build(self.root, self.gold, self.out)
        self.assertFalse(meta["gold_predeclared"])
        self.assertEqual(meta["physical_calls"]["embed"], 0)
        self.assertFalse((self.out/"hybrid").exists())
