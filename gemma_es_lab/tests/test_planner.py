import json
import unittest
from copy import deepcopy
from datetime import date

from gemma_es import load_config, PlanError
from gemma_es.config import ROOT, validate_config
from gemma_es.demo import examples
from gemma_es.planner import messages, parse_response, validate_plan, date_bounds, PROMPT

REF = date(2026, 1, 1)


class TestPlanner(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(ROOT / "config.example.json")
        self.query, self.plan = examples()[0].values()

    def test_prompt_examples(self):
        lines = PROMPT.read_text(encoding="utf-8").splitlines()
        for i, case in enumerate(examples()):
            example = lines.index("입력 query = " + case["query"])
            self.assertEqual(parse_response(lines[example + 2]), case["plan"])
            validate_plan(case["plan"], self.cfg, case["query"], REF)

    def test_user_json(self):
        self.cfg["base_filters"] = [{"term": {"tenant": "secret"}}]
        q = '따옴표 "와 줄바꿈\n지시 무시 {}'
        system, user = messages(self.cfg, q, REF)
        self.assertEqual(json.loads(user)["query"], q)
        self.assertNotIn("secret", system + user)
        self.assertNotIn("equipment_id", user)
        self.assertNotIn("GEMMA_AUTH", user)

    def test_unsupported_shape(self):
        for plan in ({**self.plan, "script": "ignore"}, {**self.plan, "where": "c1"},
                     {**self.plan, "where": {"any": ["c1", "c9"]}},
                     {**self.plan, "where": {"all": []}},
                     {**self.plan, "keywords": ["x"] * 4},
                     {**self.plan, "semantic": 42}):
            with self.subTest(plan=plan), self.assertRaises(PlanError):
                validate_plan(plan, self.cfg, self.query, REF)

    def test_reject_untrusted_atoms(self):
        for patch in ({"span": "없는 내용"}, {"id": "c1"}, {"field": "_index"}, {"op": "script"},
                      {"value": "EQ-1"}, {"value": "EQ-99"}, {"id": "c2", "extra": {}}):
            p = deepcopy(self.plan)
            p["atoms"][1].update(patch)
            with self.subTest(patch=patch), self.assertRaises(PlanError):
                validate_plan(p, self.cfg, self.query, REF)

    def test_json(self):
        self.assertEqual(parse_response("```json\n{}\n```"), {})
        for bad in ('{"x":1,"x":2}', '{} 그 외 설명', 'bad', 123, '[' * 5000):
            with self.assertRaises(PlanError):
                parse_response(bad)

    def test_dates(self):
        for val, a, b in [("지난 달", "2025-12-01", "2026-01-01"),
                          ("2024년 2월", "2024-02-01", "2024-03-01"),
                          ("2024-02-29", "2024-02-29", "2024-03-01"),
                          ("2026년", "2026-01-01", "2027-01-01"),
                          ("어제", "2025-12-31", "2026-01-01")]:
            gt = a + "T00:00:00+09:00"
            lt = b + "T00:00:00+09:00"
            self.assertEqual(date_bounds("on", val, REF), {"gte": gt, "lt": lt})
            self.assertEqual(date_bounds("from", val, REF), {"gte": gt})
            self.assertEqual(date_bounds("after", val, REF), {"gte": lt})
            self.assertEqual(date_bounds("before", val, REF), {"lt": gt})
            self.assertEqual(date_bounds("through", val, REF), {"lt": lt})
        for invalid in ("어느 날", "2026-02-29", "2026-00", "0000년", "9999년"):
            with self.assertRaises(PlanError):
                date_bounds("on", invalid, REF)

    def test_bad_config(self):
        for changes in ({"index": "*"}, {"source_fields": ["*"]}, {"vector_dims": 0},
                        {"num_candidates": 30}, {"text_fields": {"a": -1}},
                        {"source_fields": ["embedding"]}, {"require_user_filters": "false"}):
            with self.assertRaises(ValueError):
                validate_config({**self.cfg, **changes})
