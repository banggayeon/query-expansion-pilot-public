"""직접 생성과 계획 변환의 필수 조건 및 원래 검증 한도를 보호한다."""
import json
import unittest
from unittest.mock import Mock

from gemma_es.config import ROOT, load_concepts
from gemma_es.demo import ACL, example_config
from gemma_es.direct import DirectEngine
from gemma_es.direct_validator import DirectError
from gemma_es.engine import SearchEngine
from tests import test_http_cli
from tests.mini_index import MiniIndex


GROUPS = load_concepts(ROOT / "examples/concept_groups.json")
QUERY = "EQ-29 서보 드라이브 과전류 기록"
OC = {"match": {"body": "OC"}}
CURRENT = {"match": {"body": "과전류"}}
EQUIPMENT = {"term": {"equipment_id": "EQ-29"}}


def rank(view):
    return view["requests"]["bm25:1"]["query"]["bool"]["must"][0]


class ConceptTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(example_config(), concept_groups=GROUPS)

    def direct(self, node, query=QUERY):
        return DirectEngine(self.cfg).preview(query, plan={"query": node}, user_filters=ACL)

    def test_untrusted_settings_and_model_input(self):
        client = Mock()
        for groups in [None, {}, ["x"], [["a"]], [["OC", "oc"]], [["x", "y"], ["z", "y"]],
                       [["a", "x\nb"]], [["x", "b"*181]], [["x", {"match_all": {}}]]]:
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                DirectEngine(dict(self.cfg, concept_groups=groups), client)
        with self.assertRaises(DirectError):
            self.direct({"match": {"tenant": "과전류"}})
        with self.assertRaises(PermissionError):
            DirectEngine(self.cfg, client).search(QUERY, plan={"query": CURRENT})
        self.assertFalse(client.mock_calls)

    def test_object_clauses_and_untouched_guards(self):
        node = {"bool": {"filter": EQUIPMENT, "must": CURRENT, "must_not": OC,
                         "should": CURRENT, "minimum_should_match": 0}}
        out = self.direct(node)
        self.assertEqual(out["concept_expanded_goals"], ["g1"])
        expanded = rank(out)["bool"]
        self.assertEqual(expanded["must"]["bool"]["minimum_should_match"], 1)
        for key in ("filter", "must_not", "should", "minimum_should_match"):
            self.assertEqual(node["bool"][key], expanded[key])
        knn = out["requests"]["dense:1"]["knn"]["filter"]["bool"]["filter"]
        self.assertEqual(knn, ACL + [{"bool": {"filter": EQUIPMENT, "must_not": OC}}])

    def test_boundaries_exact_terms_and_existing_alternatives(self):
        for node in [
            {"match_phrase": {"body": "과전류"}},
            {"multi_match": {"query": "과전류", "type": "phrase", "fields": ["body"]}},
            {"bool": {"filter": CURRENT}},
            {"bool": {"must": [CURRENT, OC]}},
            {"bool": {"should": [CURRENT, OC], "minimum_should_match": 1}},
            {"bool": {"should": [CURRENT, {"match": {"body": "경보"}}], "minimum_should_match": 2}},
            {"match": {"body": {"query": "과전류 OC", "operator": "and"}}},
            {"match": {"body": {"query": "과전류", "minimum_should_match": "100%"}}},
        ]:
            with self.subTest(node=node):
                self.assertEqual(rank(self.direct(node)), node)
                self.assertEqual(rank(self.direct(node, QUERY + " OC")), node)
        for q in ["EQ-OC-5", "SOC", "과열", "‘OC’ 문구만", '"OC"가 명시된 기록']:
            self.assertEqual(rank(self.direct(OC, q)), OC)

    def test_combined_and_preserves_field_operator_and_all_concepts(self):
        leaf = {"multi_match": {"fields": ["title^2", "body"], "query": "서보 드라이브 과전류",
                                "operator": "and", "boost": 2}}
        out = self.direct(leaf)
        alternatives = rank(out)["bool"]["should"]
        self.assertEqual(len(alternatives), 4)
        for node in alternatives:
            self.assertEqual(node["multi_match"]["fields"], ["title^2", "body"])
            self.assertEqual(node["multi_match"]["boost"], 2)
        rows = [("서보드라이브 OC", ""), ("서보 드라이브 OC", ""), ("서보드라이브", "OC"),
                ("펌프 과전류", ""), ("서보드라이브 OV", ""), ("드라이브 OC", "")]
        db = MiniIndex([dict(_id=str(i), title=t, body=b, tenant="a") for i,(t,b) in enumerate(rows)])
        ids = {h["_id"] for h in db.search(out["requests"]["bm25:1"])["hits"]["hits"]}
        self.assertEqual(ids, {"0", "1"})

    def test_reverse_expansion_and_nested_equipment_scope(self):
        text = {"match": {"title": "서보드라이브"}}
        node = {"bool": {"should": [{"bool": {"filter": EQUIPMENT, "must": text}},
                                     {"bool": {"filter": {"term": {"equipment_id": "EQ-30"}},
                                               "must": {"match": {"body": "펌프"}}}}]}}
        result = self.direct(node, "EQ-29 서보드라이브 및 EQ-30 펌프")
        b1, b2 = rank(result)["bool"]["should"]
        self.assertEqual(b2, node["bool"]["should"][1])
        alt = b1["bool"]["must"]["bool"]["should"][1]
        self.assertEqual(alt, {"match": {"title": {"query": "서보 드라이브", "operator": "and"}}})
        knn = result["requests"]["dense:1"]["knn"]["filter"]["bool"]["filter"]
        self.assertEqual(knn, ACL + [rank(result)])

    def test_limits_revert_whole_goal(self):
        nested = CURRENT
        for _ in range(5):
            nested = {"bool": {"must": nested}}
        self.assertEqual(rank(self.direct(nested)), nested)
        self.assertEqual(self.direct(nested)["warnings"][-1]["code"], "concept_expansion_skipped")
        wide = {"match": {"body": {"query": "서보 드라이브 과전류", "operator": "and"}}}
        self.cfg["concept_groups"] = [g + ["x"+str(i), "y"+str(i)] for i,g in enumerate(GROUPS)]
        self.assertEqual(rank(self.direct(wide)), wide)
        goal = {"need": QUERY, "scope": {"filter": [{"match": "과전류"}]*10}, "verify": [],
                "rank": {"must": [{"match": "과전류"}] + [{"match": "경보"}]*9,
                         "should": [{"match": "점검"}]*9, "minimum_should_match": 0}}
        view = SearchEngine(self.cfg).preview(QUERY, user_filters=ACL, plan={"goals":[goal],"unresolved":[]})
        self.assertEqual(view["concept_expanded_goals"], [])
        self.assertEqual(view["warnings"][-1]["code"], "concept_expansion_skipped")

    def test_multiple_goals_scope_and_no_model_or_embedding_changes(self):
        plan = {"goals": [{"need": token, "rank": {"match": token}, "scope": {"match": "과전류"},
                            "verify": []} for token in ["과전류", "점검"]], "unresolved": []}
        def run(cfg):
            client = Mock()
            client.chat.return_value = json.dumps(plan)
            view = SearchEngine(cfg, client).preview(QUERY + " 점검", user_filters=ACL)
            client.chat.assert_called_once()
            client.embed.assert_not_called()
            client.search.assert_not_called()
            return view, client.chat.call_args
        before, prompts = run(example_config())
        after, updated = run(self.cfg)
        self.assertEqual(after["concept_expanded_goals"], ["g1"])
        self.assertEqual(prompts, updated)
        self.assertEqual(after["embedding_inputs"], before["embedding_inputs"])
        for route in ("bm25:0", "bm25:2", "dense:0", "dense:1", "dense:2"):
            self.assertEqual(after["requests"][route], before["requests"][route])


class ConceptCLI(unittest.TestCase):
    setUp = test_http_cli.CommandTests.setUp
    tearDown = test_http_cli.CommandTests.tearDown
    cli = test_http_cli.CommandTests.cli

    def test_preview_and_real_request_body_match(self):
        args = ("--mode", "bm25", "--direct", "--concepts", str(ROOT/"examples/concept_groups.json"),
                "--plan-file", str(ROOT/"examples/concept_plan.json"), "-q", QUERY)
        view = self.cli("preview", *args)
        self.assertEqual(view["concept_expanded_goals"], ["g1"])
        self.assertFalse(self.srv.paths)
        self.cli("search", *args)
        self.assertCountEqual(self.srv.bodies, list(view["requests"].values()))
        self.assertEqual(len(self.srv.paths), 2)
