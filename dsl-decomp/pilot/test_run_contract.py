"""실제 통제 데모에서 결측, 잘못된 경로, 비용, 실행 중단을 주입한다."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from gemma_es.demo import ACL, REF, example_config
from pilot.controlled import run_comparison
from pilot.run_contract import digest, finish, validate
from run_pilot import allocate, fixtures


class RunContractTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "new"
        self.items = list(fixtures(with_single=True))
        self.args = SimpleNamespace(out=self.root, demo=True, pool_k=41, k=10, mode="hybrid",
                                    audit_plans=False, gold_sha256=None, snapshot="example snapshot")

    def execute(self):
        with redirect_stdout(StringIO()):
            run_comparison(dict(example_config(), window=50), self.items, REF, ACL, self.args, allocate)

    def test_metadata_and_mismatched_budget(self):
        self.execute()
        manifest = validate(self.root, 41, 10)
        self.assertEqual(manifest["questions_sha256"], digest([[q, s] for q, s, _ in self.items]))
        self.assertEqual(manifest["snapshot_sha256"], digest(self.args.snapshot))
        self.assertEqual(manifest["modes"], ["bm25", "hybrid"])
        content = (self.root / "MANIFEST.json").read_text(encoding="utf-8")
        for private in (self.args.snapshot, "tenant", "GEMMA_AUTH", self.items[0][1]):
            self.assertNotIn(private, content)
        for pool, k in [(100, 10), (41, 20)]:
            with self.assertRaises(ValueError):
                validate(self.root, pool, k)

    def test_failed_plans_do_not_invalidate_the_run(self):
        for _, _, client in self.items:
            client.chat = Mock(return_value="invalid")
        self.args.audit_plans = True
        self.execute()
        self.assertTrue(validate(self.root)["audit_plans"])
        for mode in ("bm25", "hybrid"):
            for line in (self.root / mode / "runs.jsonl").read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if row["system"] != "raw":
                    self.assertEqual((row["status"], row["requested_slots"], row["ranked"]), ("partial", 0, []))

    def test_interrupted_run(self):
        self.items[-1][-1].chat = Mock(side_effect=PermissionError("denied"))
        with self.assertRaises(PermissionError):
            self.execute()
        self.assertTrue((self.root / "MANIFEST.json").exists())
        self.assertFalse((self.root / "COMPLETE.json").exists())
        with self.assertRaises(ValueError):
            validate(self.root)

    def test_completed_files_bound_to_manifest(self):
        self.args.mode = "bm25"
        self.execute()
        self.assertEqual(validate(self.root)["modes"], ["bm25"])
        with (self.root / "bm25" / "runs.jsonl").open("a", encoding="utf-8") as f:
            f.write("\n")
        with self.assertRaises(ValueError):
            validate(self.root)

    def test_missing_whole_arm_even_if_qids_are_complete(self):
        self.execute()
        (self.root / "COMPLETE.json").unlink()
        for name in ("runs.jsonl", "diagnostics.jsonl"):
            path = self.root / "bm25" / name
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("".join(line + "\n" for line in lines if json.loads(line)["system"] == "single"),
                            encoding="utf-8")
        with self.assertRaises(ValueError):
            finish(self.root)

    def test_cross_run_swap_rejected_before_sealing(self):
        self.execute()
        first = self.root
        self.root = self.args.out = first.with_name("second")
        self.execute()
        self.assertNotEqual(validate(first)["run_id"], validate(self.root)["run_id"])
        (self.root / "COMPLETE.json").unlink()
        for name in ("runs.jsonl", "diagnostics.jsonl"):
            (self.root / "hybrid" / name).write_bytes((first / "hybrid" / name).read_bytes())
        with self.assertRaisesRegex(ValueError, "다른 실행"):
            finish(self.root)

    def test_reject_wrong_statistics_before_completion(self):
        self.args.audit_plans = True
        self.execute()
        (self.root / "COMPLETE.json").unlink()
        for name, changes in [
            ("runs.jsonl", [{"ranked": []}, {"requested_slots": 100}, {"status": "partial"}, {"searches": True}]),
            ("diagnostics.jsonl", [{"offline": False}, {"route_ids": {}}, {"physical_calls": {}},
                                  {"dense_ids": []}, {"review": {}}, {"plan_sha256": digest("changed")}])
        ]:
            path = self.root / "hybrid" / name
            lines = path.read_text(encoding="utf-8").splitlines()
            for change in changes:
                with self.subTest(change=change):
                    edited = json.dumps({**json.loads(lines[0]), **change})
                    path.write_text("\n".join([edited, *lines[1:]]), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        finish(self.root)
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        finish(self.root)
        validate(self.root)
