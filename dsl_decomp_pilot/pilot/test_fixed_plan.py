import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

# Also support the standalone test command documented in pilot/README.md.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gemma_es.demo import REF, ACL, example_config
from gemma_es.transport import AccessDenied
from pilot.fixed_plan import MODES, ReplayMismatch, _sha, main, run_fixed
from run_pilot import fixtures


class FixedPlanTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(example_config(), window=50)
        self.qid, self.query, self.client = next(fixtures())
        for attr in ("chat", "search", "embed"):
            setattr(self.client, attr, Mock(wraps=getattr(self.client, attr)))

    def run_one(self, acl=ACL):
        return run_fixed(self.cfg, self.client, self.qid, self.query, REF, user_filters=acl,
                         offline=True, rotation=1)

    def test_once_and_matched(self):
        meta, pairs = self.run_one()
        self.assertEqual(meta["order"], ("dense", "hybrid", "bm25"))
        self.assertEqual(meta["plan_sha256"], _sha(self.client.case["plan"]))
        self.assertEqual(len(meta["context_sha256"]), 64)
        self.client.chat.assert_called_once()
        self.assertEqual(meta["llm_calls"], 1)
        for mode, (row, trace) in pairs.items():
            self.assertEqual(trace["mode"], mode)
            for key in ("plan_sha256", "context_sha256", "config_sha256", "as_of", "offline"):
                self.assertEqual(trace[key], meta[key])
            self.assertEqual((row["system"], row["llm_calls"], row["requested_slots"]),
                             ("planned", 0, 40))
        self.assertEqual(sum(p[0]["searches"] for p in pairs.values()), self.client.search.call_count)
        self.assertEqual(sum(p[0]["embedding_calls"] for p in pairs.values()), self.client.embed.call_count)

    def test_fallback_raw(self):
        self.client.chat.side_effect = ["bad-json", TimeoutError()]
        for reason in ("PlanError", "TimeoutError"):
            meta, pairs = self.run_one()
            self.assertIsNone(meta["plan_sha256"])
            self.assertEqual(meta["plan_failure"], reason)
            self.assertEqual(list(pairs), list(meta["order"]))
            for row, trace in pairs.values():
                self.assertEqual(row["status"], "fallback_raw")
                self.assertEqual(trace["plan_failure"], reason)
        self.assertEqual(self.client.chat.call_count, 2)

    def test_acl_and_prompt(self):
        with self.assertRaises(PermissionError):
            self.run_one(None)
        self.client.chat.assert_not_called()
        self.client.chat.side_effect = AccessDenied()
        with self.assertRaises(AccessDenied):
            self.run_one()
        self.client.chat.side_effect = None
        with patch("gemma_es.engine.SearchEngine._messages", return_value=("other", "prompt")):
            with self.assertRaises(ReplayMismatch):
                self.run_one()
        self.client.search.assert_not_called()

    def test_export(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            out = Path(folder) / "new"
            main(["--demo", "--out", str(out)])
            def lines(path):
                return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
            costs = lines(out / "planning.jsonl")
            self.assertEqual(len(costs), 3)
            self.assertEqual({c["order"][0] for c in costs}, set(MODES))
            self.assertEqual(lines(out / "COMPLETE.json")[0]["n"], 3)
            for mode in MODES:
                logs = lines(out / mode / "diagnostics.jsonl")
                self.assertEqual([d["qid"] for d in logs], [c["qid"] for c in costs])
                self.assertEqual([d["plan_sha256"] for d in logs], [c["plan_sha256"] for c in costs])
                self.assertEqual(len(lines(out / mode / "runs.jsonl")), 3)
            with self.assertRaises(FileExistsError):
                main(["--demo", "--out", str(out)])


if __name__ == "__main__":
    unittest.main()
