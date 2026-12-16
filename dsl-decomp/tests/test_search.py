"""합성 문서에 실제로 적용한 조건과 순위, 경로 격리, 회수 상태를 확인한다."""
import json
import threading
import unittest
from copy import deepcopy
from unittest.mock import Mock

from gemma_es import PlanError, SearchEngine
from gemma_es.demo import ACL, REF, Offline, example_config, examples
from gemma_es.planner import messages, parse_response
from gemma_es.transport import AccessDenied


class PipelineTests(unittest.TestCase):
    def setup_case(self, name="constraints"):
        self.case = examples()[name]
        self.q = self.case["query"]
        self.cfg = example_config()
        self.client = Offline(self.case)

    def setUp(self):
        self.setup_case()

    def search(self, **opts):
        return SearchEngine(self.cfg, self.client).search(self.q, as_of=REF, user_filters=ACL, **opts)

    def test_required_optional_negative_date_and_id(self):
        o = self.search(debug=True)
        self.assertEqual(o["status"], "ok")
        self.assertEqual([h["_id"] for h in o["hits"]], ["N1", "N2"])
        self.assertEqual([o["route_counts"][k] for k in ("bm25:1","dense:1")], [2, 2])
        self.assertTrue({"N3","N4","N5"}.intersection(h["_id"] for h in o["recovery_hits"]))
        self.assertNotIn("N7", {h["_id"] for h in o["hits"] + o["recovery_hits"]})
        r = o["requests"]
        self.assertEqual(r["dense:0"]["knn"]["filter"]["bool"]["filter"], ACL)
        self.assertEqual(r["bm25:0"]["query"]["bool"]["filter"], ACL)
        self.assertEqual(r["dense:1"]["knn"]["query_vector"], "<embedding>")
        self.assertEqual(r["dense:1"]["knn"]["filter"]["bool"]["filter"], r["bm25:1"]["query"]["bool"]["filter"])
        self.assertNotIn("embedding", o["hits"][0]["_source"])

    def test_comparison_preserves_both_goals(self):
        self.setup_case("compare")
        self.cfg["top_k"] = 2
        self.client.chat = Mock(wraps=self.client.chat)
        o = self.search()
        self.client.chat.assert_called_once()
        self.assertEqual([h["_id"] for h in o["hits"]], ["V1", "H1"])
        self.assertEqual([list(h["goals"]) for h in o["hits"]], [["g1"], ["g2"]])
        self.assertEqual([o["route_counts"][k] for k in ("bm25:1","bm25:2")], [0,0])
        self.assertEqual([g["selected"] for g in o["goals"]], [1,1])

    def test_comparison_short_window_reports_unselected_goal(self):
        self.setup_case("compare")
        self.cfg["top_k"] = 1
        o = self.search()
        self.assertEqual(o["status"], "partial")
        self.assertEqual(o["goals"][1]["state"], "not_selected")

    def test_filter_only_cannot_demote_dense_leader(self):
        self.setup_case("compare")
        plan = deepcopy(self.case["plan"])
        plan["goals"] = plan["goals"][:1]
        plan["goals"][0]["rank"] = {}
        self.assertEqual(self.search(plan=plan)["hits"][0]["_id"], "V1")
        self.assertTrue(self.search(plan=plan, mode="bm25")["hits"])

    def test_negation_keeps_failed_reset_and_flags_semantic_check(self):
        self.setup_case("negation")
        o = self.search()
        self.assertEqual(o["hits"][0]["_id"], "R1")
        self.assertIn("R2", [h["_id"] for h in o["hits"]])
        self.assertTrue(o["plan"]["goals"][0]["verify"])
        self.assertTrue(o["candidate_only"])

    def test_no_acl_stops_before_io(self):
        clients = Mock()
        with self.assertRaises(PermissionError):
            SearchEngine(self.cfg, clients).search(self.q)
        self.assertFalse(clients.mock_calls)

    def test_original_routes_start_before_plan_finishes(self):
        started = threading.Event()
        search, chat = self.client.search, self.client.chat
        def perform(body):
            started.set()
            return search(body)
        def slow(system, user):
            self.assertTrue(started.wait(3))
            return chat(system, user)
        self.client.search, self.client.chat = perform, slow
        self.assertEqual(self.search()["status"], "ok")

    def test_invalid_model_output_cannot_execute(self):
        self.client.chat = lambda *_: '{"query":{"script":{}}}'
        self.client.search = Mock(wraps=self.client.search)
        o = self.search()
        self.assertEqual(self.client.search.call_count, 2)
        self.assertEqual(o["status"], "fallback")
        self.assertFalse(o["hits"])
        self.assertTrue(o["recovery_hits"])
        self.assertIn("planner", o["issues"])
        with self.assertRaises(PlanError):
            self.search(plan={"query": {}})

    def test_bad_saved_plan_stops_before_io(self):
        clients = Mock()
        with self.assertRaises(PlanError):
            SearchEngine(self.cfg, clients).search(self.q, plan={"aggs": {}}, user_filters=ACL)
        self.assertFalse(clients.mock_calls)

    def test_shared_scope_does_not_contaminate_originals(self):
        plan = deepcopy(self.case["plan"])
        plan["goals"][0]["scope"]["filter"][1]["op"] = "before"
        o = self.search(plan=plan)
        self.assertEqual(o["status"], "partial")
        self.assertEqual(o["goals"][0]["state"], "empty")
        self.assertFalse(o["hits"])
        self.assertIn("N1", [h["_id"] for h in o["recovery_hits"]])

    def test_bad_vectors_and_failed_shards_are_isolated(self):
        self.client.embed = lambda _: [0, 0, 0]
        o = self.search()
        self.assertEqual(set(o["issues"]), {"dense:0","dense:1"})
        self.assertTrue(o["hits"])
        self.assertEqual(o["status"], "partial")
        self.client.search = lambda _: {"timed_out": False, "_shards":{"failed":1},"hits":{"hits":[]}}
        with self.assertRaises(RuntimeError):
            self.search()

    def test_timeout_discards_only_failed_route(self):
        real = self.client.search
        def service(body):
            if "query" in body and len(body["query"]["bool"]["filter"]) > 1:
                raise TimeoutError("sensitive-data")
            return real(body)
        self.client.search = service
        out = self.search()
        self.assertEqual(out["issues"], {"bm25:1":"TimeoutError"})
        self.assertNotIn("sensitive-data", json.dumps(out))
        self.assertEqual(len(out["hits"]), 2)

    def test_credentials_error_is_fatal(self):
        real = self.client.search
        def service(body):
            if "knn" in body:
                raise AccessDenied("denied")
            return real(body)
        self.client.search = service
        with self.assertRaises(AccessDenied):
            self.search()

    def test_unresolved_is_reported(self):
        plan = deepcopy(self.case["plan"])
        plan["unresolved"] = ["작업 발생일 미상"]
        o = self.search(plan=plan)
        self.assertEqual(o["status"], "partial")
        self.assertTrue(o["plan"]["unresolved"])

    def test_raw_mode_and_replay_do_not_call_chat(self):
        self.client.chat = Mock(side_effect=AssertionError("unexpected call"))
        o = self.search(raw=True, mode="bm25")
        self.assertEqual(o["status"], "raw")
        self.assertEqual(list(o["route_counts"]), ["bm25:0"])
        self.assertTrue(self.search(plan=self.case["plan"])["hits"])
        self.client.chat.assert_not_called()

    def test_preview_with_plan_offline(self):
        clients = Mock()
        p = SearchEngine(self.cfg, clients).preview(self.q, plan=self.case["plan"], as_of=REF, user_filters=ACL)
        self.assertFalse(clients.mock_calls)
        self.assertEqual(len(p["requests"]), 4)

    def test_same_document_in_two_groups(self):
        plan = deepcopy(self.case["plan"])
        g = deepcopy(plan["goals"][0])
        g["need"] = "다른 목적"
        plan["goals"].append(g)
        o = self.search(plan=plan, mode="bm25")
        self.assertEqual(len(o["hits"]), 2)
        self.assertEqual(set(o["hits"][0]["goals"]), {"g1","g2"})

    def test_duplicate_dense_requests_cached(self):
        plan = {"goals":[{"need":self.q,"scope":{},"rank":{"match":"온도"},"verify":[]}],"unresolved":[]}
        self.client.embed = Mock(wraps=self.client.embed)
        self.client.search = Mock(wraps=self.client.search)
        self.search(plan=plan)
        self.client.embed.assert_called_once()
        self.assertEqual(self.client.search.call_count, 3)

    def test_prompt_examples_compile(self):
        from gemma_es.dsl import resolve
        from gemma_es.planner import PROMPT
        lines = PROMPT.read_text(encoding="utf-8").splitlines()
        n = 0
        for index, line in enumerate(lines):
            if line.startswith("예시 "):
                resolve(self.cfg, line.split(". ",1)[1], json.loads(lines[index+1]), REF)
                n += 1
        self.assertEqual(n, 3)

    def test_model_input_does_not_include_privileged_config(self):
        self.cfg["base_filters"] = ACL
        system, user = messages(self.cfg, self.q, REF)
        data = json.loads(user)
        self.assertEqual(set(data), {"query","today_kst","fields","text_fields","max_goals"})
        self.assertNotIn("tenant", user)
        self.assertNotIn("ES_AUTH", user)
        self.assertNotIn("equipment_id",user)
        self.assertIn("minimum_should_match",system)
        with self.assertRaises(PlanError):
            parse_response('{"x":NaN}')
