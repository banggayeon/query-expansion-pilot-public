import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pilot.meaning import digest, load_conditions, prepare, records, save_csv, score, write_lines


class MeaningTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        root = Path(td.name)
        self.folder = root/"review"
        self.out = root/"report"
        self.conditions = root/"conditions.jsonl"
        self.log = root/"bm25"/"diagnostics.jsonl"
        self.log.parent.mkdir()
        write_lines(self.conditions, [dict(qid="q", query="야간 우선", conditions=[
            dict(kind="preferred", text="야간 우선", scope="전체", probe="주간도 허용")])])
        self.manifest = dict(qids=["q"], modes=["bm25"], offline=True, as_of="2026-12-15",
                             questions_sha256=digest([["q", "야간 우선"]]))
        self.logs = [dict(qid="q", system=s, status="partial" if s in ("planned", "direct") else s,
                          plan_failure="invalid" if s == "planned" else None, issues={})
                     for s in ("raw", "single", "planned", "direct")]
        for d in self.logs:
            if not d["plan_failure"]:
                clause = {"match": {"text": "야간 우선" if d["system"] == "raw" else "야간"}}
                d["review"] = dict(plan="secret", dsl={"bm25:1": {"query": clause}})

    def prep(self):
        write_lines(self.log, self.logs)
        with patch("pilot.meaning.validate", return_value=self.manifest):
            prepare(self.conditions, self.log, self.folder)

    def test_blinding_identical_clauses_and_missing_generation(self):
        self.prep()
        sheet = self.folder/"worksheet.jsonl"
        self.assertNotIn("secret", sheet.read_text(encoding="utf-8"))
        tasks = [s for s, _ in records(sheet)]
        self.assertEqual(len(tasks), 2)
        for t in tasks:
            self.assertEqual(set(t), {"task", "query", "as_of", "clauses", "conditions"})
        ratings = self.folder/"ratings.csv"
        with ratings.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            row.update(rating="unknown", reason="분석기 미확인")
        ratings.unlink()
        save_csv(ratings, rows)
        score(self.folder, self.out)
        with (self.out/"summary.csv").open(encoding="utf-8-sig") as f:
            data = {r["system"]: r for r in csv.DictReader(f) if r["kind"] == "preferred"}
        self.assertEqual(data["direct"]["partial"], "1")
        self.assertEqual(data["single"]["unknown"], "1")
        self.assertEqual(data["planned"]["invalid"], "1")
        self.assertEqual(data["planned"]["preserved_over_judged"], "")

    def test_incomplete_duplicate_and_changed_sheet(self):
        self.prep()
        with self.assertRaises(ValueError):
            score(self.folder, self.out)
        path = self.folder/"ratings.csv"
        with path.open(encoding="utf-8-sig") as f:
            rating = next(csv.DictReader(f))
        rating.update(rating="preserved", reason="가점")
        for n in (1, 2):
            path.unlink()
            save_csv(path, [rating]*n)
            with self.assertRaises(ValueError):
                score(self.folder, self.out)
        (self.folder/"worksheet.jsonl").write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "변경"):
            score(self.folder, self.out)

    def test_reject_missing_dsl_and_wrong_question(self):
        del self.logs[0]["review"]
        with self.assertRaisesRegex(ValueError, "audit-plans"):
            self.prep()
        self.manifest["questions_sha256"] = digest([["q", "야간 필수"]])
        with self.assertRaisesRegex(ValueError, "원문"):
            load_conditions(self.conditions, self.manifest)

    def test_demo_rubric_matches_queries(self):
        root = Path(__file__).resolve().parents[1]/"examples"
        cases = json.loads((root/"cases.json").read_text(encoding="utf-8"))
        h = digest([[qid, c["query"]] for qid, c in cases.items()])
        data = load_conditions(root/"conditions.jsonl", dict(qids=list(cases), questions_sha256=h))
        self.assertEqual(sum(len(x["conditions"]) for x in data.values()), 12)
