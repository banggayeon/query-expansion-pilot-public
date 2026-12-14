import json
from datetime import date
from unittest import TestCase
from unittest.mock import Mock

from gemma_es import load_config, SearchEngine, PlanError
from gemma_es.config import ROOT
from gemma_es.demo import examples, demo
from gemma_es.dsl import compile_plan

REF = date(2026, 12, 14)
ACL = {"terms": {"read_groups": ["group1"]}}


class TestEngine(TestCase):
    def setUp(self):
        self.cfg = load_config(ROOT / "config.example.json")
        self.cfg["vector_dims"] = 2
        self.query, self.plan = examples()[0].values()
        self.clients = Mock()
        self.clients.chat.return_value = json.dumps(self.plan)
        self.clients.embed.return_value = [1, 0]
        self.clients.search.return_value = {"hits": {"hits": []}}

    def compile(self, i):
        case = examples()[i]
        return compile_plan(self.cfg, case["query"], case["plan"], REF)

    def test_call_counts_and_filters(self):
        self.cfg["base_filters"] = [{"term": {"tenant": "T1"}}]
        self.cfg["require_user_filters"] = True
        self.cfg["query_prefix"] = "query: "
        engine = SearchEngine(self.cfg, self.clients)
        with self.assertRaises(PermissionError):
            engine.search(self.query)
        self.clients.chat.assert_not_called()
        out = engine.search(self.query, user_filters=[ACL], debug=True)
        self.assertTrue(out["candidate_only"])
        self.assertEqual(self.clients.chat.call_count, 1)
        self.assertEqual(self.clients.embed.call_count, 2)
        self.assertEqual(self.clients.search.call_count, 3)
        self.assertEqual(out["embedding_inputs"]["dense:0"], "query: " + self.query)
        self.assertEqual(out["deferred_atom_ids"], ["c3", "c4"])
        self.assertNotIn("must_not", json.dumps(out["requests"]))
        bm = out["requests"]["bm25:0"]["query"]["bool"]
        self.assertEqual(bm["filter"][:2], self.cfg["base_filters"] + [ACL])
        self.assertEqual(bm["filter"][2]["bool"]["filter"][1], {"term": {"equipment_id": "EQ-17"}})
        for call in self.clients.search.call_args_list:
            body = call.args[0]
            if "knn" in body:
                self.assertEqual(body["knn"]["filter"]["bool"]["filter"], bm["filter"])
                self.assertEqual(body["knn"]["query_vector"], [1, 0])
        self.assertEqual(out["requests"]["dense:0"]["knn"]["query_vector"], "<embedding>")

    def test_or_groups(self):
        out = self.compile(1)
        b = out["requests"]["bm25:0"]["query"]["bool"]
        self.assertEqual(b["filter"][0]["bool"], {"minimum_should_match": 1,
            "should": [{"term": {"equipment_id": "EQ-17"}}, {"term": {"equipment_id": "EQ-22"}}]})
        boost = b["should"][-1]["bool"]["should"]
        for branch, identifier, issue in zip(boost, ["EQ-17", "EQ-22"], ["과열", "누수"]):
            both = branch["bool"]["must"]
            self.assertEqual(both[0]["term"]["equipment_id"], identifier)
            self.assertEqual(both[1]["multi_match"]["query"], issue)
        self.assertEqual(len(out["embedding_inputs"]), 1)

    def test_or_partial_and_negated_partial(self):
        for tree in ({"any": [{"all": ["c1", "c2", "c3"]}, "c4"]},
                     {"not": self.plan["where"]}):
            out = compile_plan(self.cfg, self.query, {**self.plan, "where": tree}, REF)
            self.assertEqual(out["filter_atom_ids"], [])
            self.assertNotIn("filter", out["requests"]["dense:0"]["knn"])
            self.assertNotIn("filter", out["requests"]["bm25:0"]["query"]["bool"])

    def test_metadata_negation(self):
        out = self.compile(2)
        self.assertEqual(out["filter_atom_ids"], ["c1"])
        self.assertEqual(out["requests"]["bm25:0"]["query"]["bool"]["filter"],
                         [{"bool": {"must_not": [{"term": {"equipment_id": "EQ-17"}}]}}])
        self.assertNotIn("written_at", json.dumps(out["requests"]["dense:0"]["knn"]))

    def test_unresolved_and_untrusted_fields(self):
        self.cfg["fields"]["equipment"]["prefilter"] = False
        self.assertEqual(self.compile(0)["filter_atom_ids"], ["c1"])
        self.plan["unresolved"] = ["어떤 날짜인지 불확실"]
        out = compile_plan(self.cfg, self.query, self.plan, REF, user_filters=[ACL])
        self.assertTrue(out["warnings"])
        self.assertEqual(out["requests"]["bm25:0"]["query"]["bool"]["filter"], [ACL])

    def test_modes_and_reuse(self):
        engine = SearchEngine(self.cfg, self.clients)
        self.assertEqual(set(engine.search(self.query, mode="bm25", plan=self.plan)["route_counts"]),
                         {"bm25:0"})
        self.clients.embed.assert_not_called()
        self.assertEqual(set(engine.search(self.query, mode="dense", raw=True)["route_counts"]),
                         {"dense:0"})
        self.clients.embed.assert_called_once_with(self.query)
        saved = engine.preview(self.query, plan=self.plan)
        self.assertIn("knn", saved["requests"]["dense:0"])
        self.clients.chat.assert_not_called()
        self.assertEqual(self.clients.search.call_count, 2)

    def test_raw_keeps_acl(self):
        raw = compile_plan(self.cfg, self.query, None, REF, user_filters=[ACL])
        self.assertEqual(raw["requests"]["bm25:0"]["query"]["bool"]["filter"], [ACL])
        self.assertEqual(raw["requests"]["dense:0"]["knn"]["filter"]["bool"]["filter"], [ACL])
        self.assertEqual(raw["embedding_inputs"], {"dense:0": self.query})

    def test_malformed_or_failed(self):
        engine = SearchEngine(self.cfg, self.clients)
        self.clients.chat.return_value = '{"where":"c1"}'
        with self.assertRaises(PlanError):
            engine.search(self.query)
        self.clients.search.assert_not_called()
        self.clients.embed.return_value = [0, 0]
        with self.assertRaises(RuntimeError):
            engine.search(self.query, mode="dense", raw=True)
        self.clients.search.assert_not_called()
        self.clients.search.side_effect = RuntimeError("401")
        with self.assertRaisesRegex(RuntimeError, "401"):
            engine.search(self.query, mode="bm25", raw=True)

    def test_demo(self):
        self.assertEqual([hit["_id"] for hit in demo()["hits"]], ["A", "B", "C"])
