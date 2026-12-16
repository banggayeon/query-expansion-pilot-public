"""검색 품질과 실험의 재현성을 구별한다. FAIL 관측도 회귀 기준에 포함한다."""
import csv
import json
import os
import unittest
from unittest.mock import patch

from . import experiment as ex


def results(name):
    with (ex.HERE / name).open(encoding="utf-8") as stream:
        return {row["id"]: row for row in csv.DictReader(stream)}


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = [json.loads(s) for s in ex.INPUT.read_text(encoding="utf-8").splitlines()]
        cls.saved = results("results.csv")

    def test_inputs(self):
        self.assertEqual(self.cases, ex.generate())
        self.assertEqual(len(self.cases), len({c["id"] for c in self.cases}))
        self.assertEqual(set(self.saved), {c["id"] for c in self.cases})
        self.assertGreaterEqual(len({c["query"] for c in self.cases}), 50)
        for c in self.cases:
            self.assertTrue(all(c[f] for f in ("query", "docs", "sets", "hypothesis", "allowed", "expected")))
            for ids in c["sets"]:
                self.assertTrue(ids and set(ids) <= c["docs"].keys())
                self.assertFalse(set(ids) & set(c["conflicts"]))
            self.assertTrue(set(c["conflicts"]) <= c["docs"].keys())

    def test_semantic_oracle(self):
        c = dict(sets=[["G"], ["A", "B"]], conflicts=["X"])
        self.assertTrue(ex.passed(c, ["B", "A"]))
        self.assertFalse(ex.passed(c, ["A"]))
        self.assertFalse(ex.passed(c, ["G", "X"]))
        self.assertFalse(ex.passed(c, []))

    def test_offline_snapshot(self):
        for c in self.cases:
            with self.subTest(case=c["id"]):
                row = ex.evaluate(c)
                if c["id"][0] in ex.OFFLINE:
                    self.assertEqual({k: str(v) for k, v in row.items()},
                                     {k: v for k, v in self.saved[c["id"]].items() if v})
                else:
                    self.assertEqual(row["status"], "UNRUN")

    def test_alternative_plans(self):
        for c in self.cases:
            if c["id"].startswith("L") and c["reference"]:
                with self.subTest(case=c["id"]):
                    self.assertEqual(ex.logic.run(dict(c, plan=c["reference"]))["status"], "PASS")

    def test_budget_and_order_pairs(self):
        rows = {c["id"]: c for c in self.cases}
        for a, b, field in [("H17", "H18", "pool"), ("H19", "H20", "pool"),
                            ("H13", "H14", "plan")]:
            for key in ("query", "docs", "sets", "conflicts", "k"):
                self.assertEqual(rows[a][key], rows[b][key])
            self.assertNotEqual(rows[a][field], rows[b][field])
            self.assertEqual((self.saved[a]["status"], self.saved[b]["status"]), ("FAIL", "PASS"))

    @unittest.skipUnless(os.getenv("DSL_QA_ES_PORT"), "로컬 ES 포트 미지정")
    def test_es_replay(self):
        es = ex.elastic.Local(int(os.environ["DSL_QA_ES_PORT"]))
        extra = results("es_transfer.csv")
        for c in self.cases:
            key = c["id"]
            if key[0] in "ELH":
                with self.subTest(case=key):
                    saved = (self.saved if key.startswith("E") else extra)[key]
                    r = es.run(c)
                    self.assertEqual(r["status"], saved["status"])
                    for field in ("raw", "hits"):
                        self.assertEqual(r[field], json.loads(saved[field]))
            elif key[0] == "M":
                # 실제 모델 대신 알려진 응답으로 선택적 연결 코드만 검증한다.
                src = next(x for x in self.cases if x["id"] == c["source"])
                with patch.object(ex.Clients, "chat", return_value=json.dumps(src["plan"])) as chat:
                    r = ex.live_plan(c, ex.ROOT / "config.example.json", es)
                    chat.assert_called_once()
                    self.assertEqual(r["status"], extra[src["id"]]["status"])
