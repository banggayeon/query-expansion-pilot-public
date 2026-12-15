"""모델이 직접 쓴 ES query의 허용 범위와 합성 문서에서의 동작을 확인한다."""
from copy import deepcopy
import unittest

from gemma_es.config import ROOT, load_config
from gemma_es.direct_validator import DirectError, validate_direct
from gemma_es.planner import PlanError
from tests.mini_index import MiniIndex


QUESTION = "2026년 11월 작성된 EQ-17과 EQ-28의 모터 진동 관련 기록"
START = "2026-11-01T00:00:00+09:00"
END = "2026-12-01T00:00:00+09:00"
MATCH = {"match": {"title": "모터"}}
TERM = {"term": {"equipment_id": "EQ-17"}}


class DirectValidatorTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(ROOT / "config.example.json")
        self.index = MiniIndex([
            {"_id": "A", "equipment_id": "EQ-17", "written_at": "2026-10-31T15:00:00Z",
             "title": "모터 진동", "body": "모터 과열 진동"},
            {"_id": "B", "equipment_id": "EQ-28", "written_at": END,
             "title": "모터", "body": "압력"},
            {"_id": "C", "equipment_id": "EQ-38", "title": "점검"},
        ])

    def validate(self, clause):
        return validate_direct(self.cfg, QUESTION, {"query": clause})

    def reject(self, *clauses):
        for clause in clauses:
            with self.subTest(clause=clause), self.assertRaises(PlanError):
                self.validate(clause)

    def scores(self, clause):
        self.validate(clause)
        hits = self.index.search({"query": clause})["hits"]["hits"]
        return {hit["_id"]: hit["_score"] for hit in hits}

    def test_native_tree_and_implicit_defaults_preserved(self):
        # 단일 절과 목록, 원문에 없는 확장 어휘, 가중치, 선택 조건을 그대로 둔다.
        document = {"query": {"bool": {
            "filter": TERM, "must": [MATCH], "boost": 1.5,
            "should": {"multi_match": {"fields": ["title^2.5", "body"], "query": "결함 진단",
                                       "type": "best_fields", "operator": "AND"}},
            "must_not": {"dis_max": {"queries": [{"match": {"body": "폐기"}},
                                                 {"match_phrase": {"title": "점검 예정"}}]}},
        }}}
        before = deepcopy(document)
        warnings = validate_direct(self.cfg, QUESTION, document)
        self.assertEqual(document, before)
        self.assertCountEqual([w["code"] for w in warnings],
                              ["implicit_optional_should", "same_field_and", "must_not_match"])
        self.assertIn("query.bool.must_not[0].dis_max.queries[0]", [w["path"] for w in warnings])
        self.assertEqual(self.scores(document["query"]), {"A": 1.5})

    def test_dis_max_terms_constant_score_and_exists(self):
        boosted = {"term": {"equipment_id": {"value": "EQ-17", "boost": 2}}}
        ids = {"terms": {"equipment_id": ["EQ-17", "EQ-28"], "boost": 3}}
        self.assertEqual(self.scores(ids), {"A": 3, "B": 3})
        query = {"dis_max": {"queries": [boosted, {"constant_score": {"filter": ids, "boost": 1}}],
                             "tie_breaker": 0.25, "boost": 2}}
        self.assertEqual(self.scores(query), {"A": 4.5, "B": 2})
        for field in ("body", "written_at"):
            self.assertEqual(self.scores({"exists": {"field": field}}), {"A": 1, "B": 1})

    def test_native_or_keeps_equipment_and_symptom_pairs_together(self):
        def pair(asset, symptom):
            return {"bool": {"filter": {"term": {"equipment_id": asset}},
                             "must": {"match": {"body": symptom}}}}

        paired = {"bool": {"should": [pair("EQ-17", "진동"), pair("EQ-28", "압력")]}}
        swapped = {"bool": {"should": [pair("EQ-17", "압력"), pair("EQ-28", "진동")]}}
        self.assertEqual(self.scores(paired), {"A": 1, "B": 1})
        self.assertEqual(self.scores(swapped), {})

    def test_multi_match_score_modes_and_phrase(self):
        params = {"query": "모터", "fields": ["title^2", "body"]}
        for kind, expected in [("best_fields", 2), ("most_fields", 3)]:
            self.assertEqual(self.scores({"multi_match": dict(params, type=kind)}),
                             {"A": expected, "B": 2})
        self.assertEqual(self.scores({"multi_match": dict(params, tie_breaker=0.5)}),
                         {"A": 2.5, "B": 2})
        phrase = {"query": "모터 진동", "slop": 1, "boost": 2}
        self.assertEqual(self.scores({"match_phrase": {"body": phrase}}), {"A": 4})
        self.assertEqual(self.scores({"multi_match": dict(phrase, type="phrase", fields=["body"])}),
                         {"A": 4})

    def test_integer_percent_minimum_and_optional_should(self):
        for value in (2, "67%"):
            title = {"match": {"title": {"query": "모터 진동 고장", "minimum_should_match": value}}}
            self.assertEqual(self.scores(title), {"A": 2})
            clauses = [MATCH, TERM, {"match": {"title": "점검"}}]
            self.assertEqual(self.scores({"bool": {"should": clauses, "minimum_should_match": value}}),
                             {"A": 2})
        optional = {"bool": {"must": MATCH, "should": TERM, "minimum_should_match": 0}}
        self.assertEqual(self.validate(optional), [])
        self.assertEqual(self.scores(optional), {"A": 2, "B": 1})

    def test_ranges_compare_instants_and_preserve_open_endpoints(self):
        for values, expected in [
            ({"gte": START, "lt": END, "format": "strict_date_optional_time"}, {"A": 1}),
            ({"gt": START, "lte": END, "boost": 2}, {"B": 2}),
            ({"gte": START, "lte": "2026-10-31T15:00:00.000Z"}, {"A": 1}),
        ]:
            self.assertEqual(self.scores({"range": {"written_at": values}}), expected)

    def test_invalid_range_type_format_calendar_and_order(self):
        self.reject({"range": {"equipment_id": {"gt": START}}}, {"term": {"written_at": START}})
        for bounds in ({}, {"format": "strict_date_optional_time"}, {"gt": START, "gte": START},
                       {"lt": END, "lte": END}, {"gt": END, "lte": START}, {"gte": END, "lt": END},
                       {"lt": END, "format": "epoch_millis"}, {"gte": START, "time_zone": "+09:00"}):
            self.reject({"range": {"written_at": bounds}})
        for value in ("now-1M/M", "2026-11-01", "2026-11-01T00:00:00", "2026-02-29T00:00:00Z",
                      "2026-11-01T00:00:00+25:00", None, 2026):
            self.reject({"range": {"written_at": {"gte": value}}})

    def test_keyword_grounding_pattern_and_lookup_rejection(self):
        for value in ("EQ-1", "EQ-99", "2026", True, ["EQ-17"], {"value": "EQ-17", "extra": 1}):
            self.reject({"term": {"equipment_id": value}})
        for values in ([], ["EQ-17", "EQ-99"], ["EQ-17"] * 13, "EQ-17",
                       {"index": "other", "id": "42", "path": "allowed"}):
            self.reject({"terms": {"equipment_id": values}})
        self.cfg["fields"]["equipment"]["prefilter"] = False
        self.reject(TERM, {"exists": {"field": "equipment_id"}})

    def test_only_query_envelope_and_one_operator_per_node(self):
        for doc in (None, [], {}, MATCH, {"query": None}, {"query": {}}, {"query": {**MATCH, **TERM}}):
            with self.subTest(doc=doc), self.assertRaises(DirectError):
                validate_direct(self.cfg, QUESTION, doc)
        for key in ("index", "size", "sort", "_source", "knn", "runtime_mappings", "aggs",
                    "post_filter", "rescore", "script_fields", "timeout"):
            with self.subTest(key=key), self.assertRaises(DirectError):
                validate_direct(self.cfg, QUESTION, {"query": MATCH, key: {}})

    def test_forbidden_operators_even_inside_compound_queries(self):
        for op in ("script", "script_score", "query_string", "simple_query_string", "wildcard",
                   "prefix", "regexp", "fuzzy", "knn", "ids", "wrapper", "match_all", "function_score"):
            nested = {"constant_score": {"filter": {"dis_max": {"queries": [MATCH, {op: {"x": 1}}]}}}}
            with self.subTest(op=op), self.assertRaises(DirectError) as error:
                self.validate(nested)
            self.assertEqual(error.exception.code, "operator")

    def test_field_expansion_and_unlisted_fields(self):
        self.reject({"multi_match": {"query": "x"}}, {"match": {"title": "x", "body": "x"}},
                    {"term": {"tenant": "EQ-17"}}, {"term": {"equipment": "EQ-17"}})
        for name in ("*", "title.*", "tenant", "embedding", "equipment_id", "_id", "body^2"):
            self.reject({"match": {name: "x"}}, {"match_phrase": {name: "x"}})
        for fields in ([], "title", ["*"], ["title", "tenant^2"], ["title.*"], ["body", "body^2"],
                       ["body^0"], ["title^5.1"], ["body^2^2"], ["title^NaN"], [None]):
            self.reject({"multi_match": {"query": "x", "fields": fields}})
        for field in ("*", "tenant", "_source", "embedding"):
            self.reject({"exists": {"field": field}})

    def test_uses_configured_paths_and_field_limit(self):
        self.cfg["fields"]["equipment"]["path"] = "asset.keyword"
        self.cfg["text_fields"] = {f"notes.part{i}": 1 for i in range(16)}
        fields = list(self.cfg["text_fields"])
        self.assertEqual(self.validate({"term": {"asset.keyword": "EQ-17"}}), [])
        self.assertEqual(self.validate({"multi_match": {"query": "모터", "fields": fields}}), [])
        self.reject(TERM, MATCH, {"multi_match": {"query": "모터", "fields": fields + [fields[0]]}})

    def test_invalid_text_options_and_numeric_types(self):
        for value in ("", " a", "a\nb", "a" * 181, None, [], True):
            self.reject({"match": {"title": {"query": value}}})
        for bad in (True, 0, 5.01, "2", float("nan"), float("inf"), 10 ** 500):
            self.reject({"match": {"body": {"query": "x", "boost": bad}}},
                        {"terms": {"equipment_id": ["EQ-17"], "boost": bad}})
        for bad in (-1, 11, True, 1.5):
            self.reject({"match_phrase": {"title": {"query": "x", "slop": bad}}})
        for bad in (True, -0.1, 1.1, "0.5"):
            self.reject({"dis_max": {"queries": [MATCH], "tie_breaker": bad}})
        for options in ({"slop": 1}, {"operator": "xor"}, {"fuzziness": "AUTO"},
                        {"analyzer": "other"}, {"zero_terms_query": "all"}, {"minimum_should_match": 65}):
            self.reject({"match": {"title": {"query": "x", **options}}})
        self.reject({"multi_match": {"query": "x", "fields": ["body"], "type": "cross_fields"}},
                    {"multi_match": {"query": "x", "fields": ["body"], "type": "phrase", "operator": "or"}},
                    {"match_phrase": {"title": {"query": "x", "minimum_should_match": 1}}})

    def test_bool_and_compound_limits(self):
        for bad in (0, -1, True, "1", "0%", "101%", 3, "2<-1"):
            self.reject({"bool": {"should": [MATCH, TERM], "minimum_should_match": bad}})
        self.reject({"bool": {"must": MATCH, "minimum_should_match": 1}},
                    {"bool": {"must_not": MATCH}}, {"bool": {"filter": []}},
                    {"bool": {"must": [MATCH] * 13}}, {"dis_max": {"queries": [MATCH] * 13}},
                    {"dis_max": {"queries": MATCH}}, {"constant_score": {"filter": [MATCH]}})

    def test_depth_and_nodes_count_across_branches(self):
        tree = MATCH
        for _ in range(5):
            tree = {"constant_score": {"filter": tree}}
        self.validate(tree)
        self.reject({"bool": {"must": tree}})
        # 최상위 1개 + 그룹 3개 + 말단 28개.
        groups = [{"bool": {"must": [MATCH] * count}} for count in (12, 12, 4)]
        self.validate({"dis_max": {"queries": groups}})
        groups[-1]["bool"]["must"].append(MATCH)
        self.reject({"dis_max": {"queries": groups}})

    def test_work_budget_counts_fields_tokens_and_slop(self):
        phrase = {"multi_match": {"fields": ["title", "body"], "query": " ".join(["가"] * 12),
                                  "type": "phrase", "slop": 7}}
        # 4개 절 × 2개 필드 × 12개 단어 × (1 + 7) = 768
        self.validate({"bool": {"must": [phrase] * 4}})
        with self.assertRaises(DirectError) as error:
            self.validate({"bool": {"must": [phrase] * 4, "filter": TERM}})
        self.assertEqual(error.exception.code, "work_limit")

    def test_size_limit_counts_encoded_bytes(self):
        self.cfg["fields"]["equipment"].pop("pattern")
        values = ["가" * 120 + str(i) for i in range(12)]
        clause = {"terms": {"equipment_id": values}}
        doc = {"query": {"bool": {"filter": [clause] * 8}}}
        with self.assertRaises(DirectError) as error:
            validate_direct(self.cfg, " ".join(values), doc)
        self.assertEqual(error.exception.code, "size")

    def test_rejection_diagnostic_omits_untrusted_input(self):
        with self.assertRaises(DirectError) as error:
            self.validate({"bool": {"must": [MATCH, {"match": {"secret-field": "sensitive"}}]}})
        message = str(error.exception)
        self.assertIn("query.bool.must[1]", message)
        for private in ("secret-field", "sensitive", QUESTION):
            self.assertNotIn(private, message)
