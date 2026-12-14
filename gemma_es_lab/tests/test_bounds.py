"""논리식과 범위 경계의 반례를 회귀 검사한다."""
from datetime import date
from itertools import product
import json
from unittest import TestCase

from gemma_es import PlanError, load_config
from gemma_es.config import ROOT
from gemma_es.demo import examples
from gemma_es.dsl import compile_plan, _project
from gemma_es.planner import validate_plan


def logical(node, values):
    if isinstance(node, str):
        return values[node]
    op, children = next(iter(node.items()))
    if op == "not":
        return not logical(children, values)
    return (any if op == "any" else all)(logical(c, values) for c in children)


def matches(q, values):
    if "term" in q:
        return values[q["term"]["test"]]
    b = q["bool"]
    if "must_not" in b:
        return not matches(b["must_not"][0], values)
    if "filter" in b:
        return all(matches(c, values) for c in b["filter"])
    assert b["minimum_should_match"] == 1
    return any(matches(c, values) for c in b["should"])


class TestBounds(TestCase):
    def setUp(self):
        self.cfg = load_config(ROOT / "config.example.json")
        self.ref = date(2026, 12, 14)

    def test_projection_truth_table(self):
        # 2진 연산 두 개와 여러 부정의 조합. 모델이 논리식을 올바르게 만들었다고 가정한다.
        for outer, inner in product(["all", "any"], repeat=2):
            for nx, ny, nz, ni, no in product([False, True], repeat=5):
                def neg(x, flag):
                    return {"not": x} if flag else x
                sub = neg({inner: [neg("a", nx), neg("b", ny)]}, ni)
                tree = neg({outer: [sub, neg("c", nz)]}, no)
                for enabled in product([False, True], repeat=3):
                    leaves = {k: {"term": {"test": k}} if ok else None
                              for k, ok in zip("abc", enabled)}
                    upper = _project(tree, leaves)[0]
                    lower = _project(tree, leaves, sufficient=True)[0]
                    for vals in product([False, True], repeat=3):
                        values = dict(zip("abc", vals))
                        truth = logical(tree, values)
                        self.assertTrue(upper is None or not truth or matches(upper, values))
                        self.assertTrue(lower is None or truth or not matches(lower, values))

    def test_metadata_or_body(self):
        case = examples()[1]
        p = case["plan"]
        p["atoms"] = [p["atoms"][0], p["atoms"][3]]
        p["where"] = {"any": ["c1", "c4"]}
        p["keywords"] = ["누수"]
        out = compile_plan(self.cfg, "EQ-17 기록 또는 누수", p, self.ref)
        b = out["requests"]["bm25:0"]["query"]["bool"]
        self.assertNotIn("filter", b)
        self.assertIn({"constant_score": {"filter": {"term": {"equipment_id": "EQ-17"}}}},
                      b["must"][0]["bool"]["should"])

    def test_date_fragment(self):
        for span, value in (("2026년 11월 15일", "2026년"), ("2026년 11월 15일", "2026년 11월"),
                            ("2026-11-15", "2026-11"), ("2026년 11월", "2026년 1월")):
            p = {"atoms": [{"id": "c1", "field": "written", "op": "after",
                            "span": span, "value": value}],
                 "where": "c1", "keywords": [], "semantic": "", "unresolved": []}
            with self.subTest(value=value), self.assertRaises(PlanError):
                validate_plan(p, self.cfg, span + " 이후 작성", self.ref)

    def test_no_negative_boost(self):
        case = examples()[0]
        out = compile_plan(self.cfg, case["query"], case["plan"], self.ref)
        self.assertNotIn("리셋", json.dumps(out["requests"]["bm25:0"], ensure_ascii=False))

    def test_no_text_constraints(self):
        case = examples()[0]
        p = case["plan"]
        p.update(atoms=p["atoms"][:2], where={"all": ["c1", "c2"]}, keywords=[], semantic="")
        out = compile_plan(self.cfg, "2026년 11월 작성된 EQ-17", p, self.ref)
        self.assertEqual(set(out["requests"]["bm25:0"]["query"]["bool"]), {"filter"})
