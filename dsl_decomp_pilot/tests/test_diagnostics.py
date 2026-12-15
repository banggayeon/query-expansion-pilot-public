"""후보 검색과 계획 검증 상태를 구분하는 로컬 회귀 검사."""
import unittest
from unittest.mock import Mock

from gemma_es.demo import ACL, REF, Offline, example_config, examples
from gemma_es.engine import SearchEngine


def one_goal(need, rank, scope=None):
    return {"goals": [{"need": need, "rank": rank, "scope": scope or {}, "verify": []}],
            "unresolved": []}


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.case = examples()["constraints"]
        self.client = Offline(self.case)
        self.engine = SearchEngine(example_config(), self.client)
        self.options = {"as_of": REF, "user_filters": ACL}

    def test_baseline_alone_does_not_count_as_success(self):
        q = "온도 진공"
        plan = one_goal(q, {"must": [{"match": "온도"}, {"match": "진공"}]})
        result = self.engine.search(q, plan=plan, mode="bm25", **self.options)
        goal = result["goals"][0]
        self.assertEqual(result["status"], "partial")
        self.assertEqual(goal["state"], "retrieved")
        self.assertTrue(goal["baseline_only"])
        self.assertEqual((goal["own_state"], goal["own_count"], goal["own_top"]), ("empty", 0, []))
        self.assertTrue(goal["top"])

    def test_failed_goal_is_different_from_empty(self):
        q = "온도 진공"
        plan = one_goal(q, {"match": "진공"})
        real = self.client.search

        def search(body):
            if body["query"]["bool"]["must"][0]["multi_match"]["query"] == "진공":
                raise TimeoutError()
            return real(body)

        self.client.search = search
        result = self.engine.search(q, plan=plan, mode="bm25", **self.options)
        self.assertEqual(result["goals"][0]["own_state"], "failed")
        self.assertTrue(result["goals"][0]["baseline_only"])
        self.assertEqual(result["status"], "partial")

    def test_own_count_is_unique_before_top_k(self):
        cfg = example_config()
        cfg["top_k"] = 1
        result = SearchEngine(cfg, self.client).search(self.case["query"], **self.options)
        goal = result["goals"][0]
        self.assertEqual((goal["own_count"], len(goal["own_top"])), (2, 1))
        self.assertEqual(goal["own_top"], goal["top"])
        self.assertFalse(goal["baseline_only"])
        self.assertEqual(result["verification"], "not_requested")

    def test_reused_routes_identify_single_actual_call(self):
        q = self.case["query"]
        plan = one_goal(q, {"match": "온도"})
        self.client.search = Mock(wraps=self.client.search)
        preview = self.engine.preview(q, plan=plan, mode="dense", **self.options)
        self.client.search.assert_not_called()
        result = self.engine.search(q, plan=plan, mode="dense", **self.options)
        self.client.search.assert_called_once()
        self.assertEqual(preview["reused_routes"], {"dense:1": "dense:0"})
        self.assertEqual(preview["reused_routes"], result["reused_routes"])
        self.assertEqual(result["goals"][0]["own_state"], "retrieved")

    def test_negative_match_warning_is_nonblocking(self):
        q = "센서 기록 중 점검 예정 문구 제외"
        self.client.index.docs.append(dict(self.client.index.docs[0], _id="NEW", body="센서 점검 완료"))
        cfg = example_config()
        cfg["top_k"] = 10
        engine = SearchEngine(cfg, self.client)
        for node, expected in [({"match": "점검 예정"}, "or"),
                               ({"match": "점검 예정", "operator": "and"}, "and"),
                               ({"match_phrase": "점검 예정", "slop": 0}, None)]:
            with self.subTest(node=node):
                scope = {"filter": [{"must_not": [node]}]}
                plan = one_goal(q, {"match": "센서"}, scope)
                preview = engine.preview(q, plan=plan, mode="bm25", **self.options)
                result = engine.search(q, plan=plan, mode="bm25", **self.options)
                self.assertEqual(result["status"], "ok")
                self.assertEqual(preview["warnings"], result["warnings"])
                self.assertEqual("NEW" in {h["_id"] for h in result["hits"]}, expected != "or")
                if expected:
                    warning, = result["warnings"]
                    self.assertEqual(warning["operator"], expected)
                    self.assertEqual(warning["path"], "goals[0].scope.filter[0].must_not[0]")
                    self.assertIn("match_phrase", warning["message"])
                else:
                    self.assertFalse(result["warnings"])

    def test_verification_is_separate_from_retrieval_and_unresolved(self):
        case = examples()["negation"]
        engine = SearchEngine(example_config(), Offline(case))
        result = engine.search(case["query"], **self.options)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["verification"], "pending")
        self.assertTrue(result["goals"][0]["verify_required"])
        self.assertFalse(result["has_unresolved"])
        case["plan"]["unresolved"] = ["조치 날짜 미상"]
        result = engine.search(case["query"], **self.options)
        self.assertEqual(result["status"], "partial")
        self.assertTrue(result["has_unresolved"])
        self.assertEqual(result["verification"], "pending")
        raw = engine.search(case["query"], raw=True, **self.options)
        self.assertEqual(raw["verification"], "no_plan")
