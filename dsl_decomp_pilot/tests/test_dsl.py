"""질의 트리 검증, ES 변환, 합성 문서에서의 필수·선택 조건 동작을 확인한다."""
import unittest
from datetime import date

from gemma_es.config import ROOT, load_config, validate_config
from gemma_es.dsl import access_filters, fill_vector, requests_for, resolve
from gemma_es.planner import PlanError, date_bounds, parse_response
from tests.mini_index import MiniIndex


Q = "2026년 11월 작성된 EQ-17의 온도 또는 압력 알람 중 테스트 문서는 제외"
REF = date(2026, 12, 15)
ID = {"field": "equipment", "op": "eq", "value": "EQ-17"}
MONTH = {"field": "written", "op": "on", "value": "2026년 11월"}
ACL = {"term": {"tenant": "public"}}


def plan(rank=None, scope=None):
    goal = {"need": "알람 발생 기록", "scope": scope or {}, "rank": rank or {}, "verify": []}
    return {"goals": [goal], "unresolved": []}


class CompilerTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(ROOT / "config.example.json")
        self.cfg.update(vector_dims=2, query_prefix="query: ")
        self.index = MiniIndex([
            {"_id": str(i), "title": "", "body": text, "tenant": tenant,
             "written_at": when, "equipment_id": equipment, "embedding": [1, 0]}
            for i, (text, tenant, when, equipment) in enumerate([
                ("온도 알람", "public", "2026-10-31T15:00:00Z", "EQ-17"),
                ("압력 경고 알람", "public", "2026-11-30T14:59:59Z", "EQ-17"),
                ("알람", "public", "2026-11-10T15:00:00Z", "EQ-17"),
                ("온도 알람 테스트", "public", "2026-11-10T15:00:00Z", "EQ-17"),
                ("온도 알람", "public", "2026-11-30T15:00:00Z", "EQ-17"),
                ("온도 알람", "private", "2026-11-10T15:00:00Z", "EQ-17"),
                ("온도 알람", "public", "2026-11-10T15:00:00Z", "EQ-18"),
            ])
        ])
        self.scope = {"filter": [ID, MONTH], "must_not": [{"match": "테스트"}]}

    def build(self, rank=None):
        goal, = resolve(self.cfg, Q, plan(rank, self.scope), REF)
        bodies, inputs = requests_for(self.cfg, [ACL], "hybrid", 1, goal["need"],
                                      goal["scope"], goal["rank"])
        self.assertEqual(inputs, {"dense:1": "query: 알람 발생 기록"})
        fill_vector(bodies["dense:1"], [1.0, 0.0], 2)
        return bodies["bm25:1"], bodies["dense:1"]

    def ids(self, body):
        return {hit["_id"] for hit in self.index.search(body)["hits"]["hits"]}

    def test_shared_scope_and_authorization_include_kst_start_exclude_end(self):
        bm25, dense = self.build()
        filters = bm25["query"]["bool"]["filter"]
        self.assertEqual(filters, dense["knn"]["filter"]["bool"]["filter"])
        self.assertEqual(filters[0], ACL)
        self.assertEqual(filters[1]["bool"]["filter"][0], {"term": {"equipment_id": "EQ-17"}})
        for body in (bm25, dense):
            self.assertEqual(self.ids(body), {"0", "1", "2"})
            self.assertEqual(body["timeout"], "5000ms")
            self.assertNotIn("embedding", body["_source"])

    def test_required_and_optional_or(self):
        rank = {"must": [{"match": "알람"}], "should": [{"match": "온도"}, {"match": "압력"}]}
        for minimum, expected in [(1, {"0", "1"}), (0, {"0", "1", "2"}), (2, set())]:
            bm25, dense = self.build(dict(rank, minimum_should_match=minimum))
            self.assertEqual(self.ids(bm25), expected)
            self.assertEqual(self.ids(dense), {"0", "1", "2"})

    def test_nested_or_not_weakened_by_outer_filter(self):
        rank = {"must": [{"match": "알람"},
                         {"should": [{"match": "온도"}, {"match": "압력"}]}]}
        bm25, _ = self.build(rank)
        self.assertEqual(self.ids(bm25), {"0", "1"})

    def test_negation_stays_in_lexical_route_when_part_of_rank(self):
        bm25, dense = self.build({"must": [{"match": "알람"}], "must_not": [{"match": "압력"}]})
        self.assertEqual(self.ids(bm25), {"0", "2"})
        self.assertEqual(self.ids(dense), {"0", "1", "2"})

    def test_single_and_multi_field_phrase_slop(self):
        for fields in ({"field": "body"}, {}):
            for slop, expected in [(0, set()), (1, {"1"})]:
                bm25, _ = self.build({"match_phrase": "압력 알람", "slop": slop, **fields})
                self.assertEqual(self.ids(bm25), expected)

    def test_match_operator_and_boost(self):
        bm25, _ = self.build({"field": "body", "match": "압력 알람", "operator": "and", "boost": 2})
        params = bm25["query"]["bool"]["must"][0]["match"]["body"]
        self.assertEqual(params, {"query": "압력 알람", "operator": "and", "boost": 2})
        self.assertEqual(self.ids(bm25), {"1"})

    def test_reject_ambiguous_or_and_invalid_minimum(self):
        mixed = {"must": [{"match": "알람"}], "should": [{"match": "온도"}]}
        for rank in (mixed, {"should": [{"match": "온도"}], "minimum_should_match": 0},
                     {**mixed, "minimum_should_match": 2}, {**mixed, "minimum_should_match": True},
                     {"must": [{"match": "알람"}], "minimum_should_match": 1}):
            with self.subTest(rank=rank), self.assertRaises(PlanError):
                resolve(self.cfg, Q, plan(rank), REF)
        with self.assertRaises(PlanError):
            resolve(self.cfg, Q, plan(scope={**mixed, "minimum_should_match": 0}), REF)

    def test_untrusted_fields_operators_and_values(self):
        for rank in ({"match": "온도", "field": "*"}, {"match": "온도", "field": "tenant"},
                     {"match": "온도", "operator": "xor"}, {"match_phrase": "압력", "slop": 11},
                     {"match_phrase": "압력", "slop": True}, {"match": "압력", "boost": 0},
                     {"match": "압력", "boost": float("nan")}, {"match": "압력", "size": 200},
                     {"script": {}}, {"must_not": [{"match": "온도"}]}, ID):
            with self.subTest(rank=rank), self.assertRaises(PlanError):
                resolve(self.cfg, Q, plan(rank), REF)

    def test_reject_invented_and_truncated_constraints(self):
        for scope in (dict(ID, value="EQ-1"), dict(ID, value="EQ-18"), dict(ID, field="tenant"),
                      dict(ID, op="before"), dict(MONTH, value="2026년"), dict(MONTH, op="eq"),
                      {"match": "온도", "boost": 2}, {"match_phrase": "재발"}):
            with self.subTest(scope=scope), self.assertRaises(PlanError):
                resolve(self.cfg, Q, plan(scope=scope), REF)
        self.cfg["fields"]["equipment"]["prefilter"] = False
        with self.assertRaises(PlanError):
            resolve(self.cfg, Q, plan(scope=ID), REF)

    def test_dates_relative_leap_year_and_invalid_date(self):
        self.assertEqual(date_bounds("on", "지난달", date(2024, 3, 2)),
                         {"gte": "2024-02-01T00:00:00+09:00", "lt": "2024-03-01T00:00:00+09:00"})
        self.assertEqual(date_bounds("after", "2024-02-29", REF), {"gte": "2024-03-01T00:00:00+09:00"})
        with self.assertRaises(PlanError):
            date_bounds("on", "2026-02-29", REF)

    def test_depth_width_and_total_node_limits(self):
        leaf = {"match": "알람"}
        tree = leaf
        for _ in range(5):
            tree = {"must": [tree]}
        resolve(self.cfg, Q, plan(tree), REF)
        for rank in ({"must": [tree]}, {"must": [leaf] * 13},
                     {"must": [{"should": [leaf] * 12}] * 3}):
            with self.subTest(rank=rank), self.assertRaises(PlanError):
                resolve(self.cfg, Q, plan(rank), REF)

    def test_plan_root_goal_bounds_and_duplicates(self):
        p = plan(scope=ID)
        for bad in ([], plan(), {**p, "index": "any"}, {**p, "goals": []},
                    {**p, "goals": p["goals"] * 2}, {**p, "goals": p["goals"] * 4}):
            with self.subTest(bad=bad), self.assertRaises(PlanError):
                resolve(self.cfg, Q, bad, REF)

    def test_invalid_json_and_duplicate_fields(self):
        for raw in (None, "", "[] {}", '{"x":', '{"g":{"must":[],"must":[]}}', " " * 32001):
            with self.assertRaises(PlanError):
                parse_response(raw)

    def test_invalid_vectors_do_not_modify_body(self):
        body = {"knn": {"query_vector": "<embedding>"}}
        for vec in ([], [1], [1, 0, 0], [0, 0], [True, 1], [0, None], [1, float("nan")],
                    [float("inf"), 1], [10 ** 1000, 1]):
            with self.assertRaises(RuntimeError):
                fill_vector(body, vec, 2)
            self.assertEqual(body["knn"]["query_vector"], "<embedding>")

    def test_access_filters_fail_closed_and_copied(self):
        self.cfg.update(base_filters=[ACL], require_user_filters=True)
        with self.assertRaises(PermissionError):
            access_filters(self.cfg, [])
        with self.assertRaises(ValueError):
            access_filters(self.cfg, [{}])
        original = {"term": {"user": "one"}}
        acl = access_filters(self.cfg, [original])
        acl[1]["term"]["user"] = "two"
        self.assertEqual(original["term"]["user"], "one")
        for mode, keys in [("bm25", {"bm25:0"}), ("dense", {"dense:0"}),
                           ("hybrid", {"bm25:0", "dense:0"})]:
            requests, _ = requests_for(self.cfg, acl, mode, 0, Q)
            self.assertEqual(set(requests), keys)

    def test_invalid_config(self):
        for change in ({"index": "*"}, {"max_goals": 4}, {"search_timeout_ms": -1},
                       {"num_candidates": self.cfg["window"]}, {"source_fields": ["embedding"]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_config({**self.cfg, **change})
