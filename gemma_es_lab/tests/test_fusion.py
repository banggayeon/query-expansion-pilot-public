"""서로 다른 검색 경로의 중복, 순위 및 부분 실패 검증."""

import copy
import unittest

from gemma_es.fusion import fuse


def response(*ids, index="notes"):
    return {"hits": {"hits": [
        {"_index": index, "_id": i, "_source": {"title": i}, "_score": 0.5}
        for i in ids
    ]}}


class FusionTest(unittest.TestCase):
    def setUp(self):
        self.cfg = {"top_k": 10, "rrf_k": 60, "weights": {"bm25": 1.0, "dense": 1.0}}

    def test_rewrites_only_contribute_once_per_family(self):
        routes = {
            "bm25:0": response("A", "B"),
            "bm25:1": response("A", "C", "B"),
            "bm25:2": response("A", "C"),
            "dense:0": response("D", "B"),
            "dense:1": response("B", "D"),
        }
        routes["bm25:0"]["hits"]["hits"][0]["_score"] = 1e6
        original = copy.deepcopy(routes)
        hits = fuse(self.cfg, routes)
        self.assertEqual(hits[0]["_id"], "B")
        self.assertEqual(hits[0]["ranks"], {
            "bm25:0": 2, "bm25:1": 3, "dense:0": 2, "dense:1": 1
        })
        self.assertAlmostEqual(hits[0]["rrf_score"], 1 / 62 + 1 / 61)
        self.assertAlmostEqual(next(h for h in hits if h["_id"] == "A")["rrf_score"], 1 / 61)
        self.assertEqual(routes, original)

    def test_weight_limit_and_single_route(self):
        self.cfg.update(top_k=1, rrf_k=0, weights={"bm25": 0.5, "dense": 2})
        self.assertEqual(fuse(self.cfg, {"dense:0": response("B", "A"),
                                         "bm25:0": response("A", "B")}), [
            {"_id": "B", "_index": "notes", "_source": {"title": "B"},
             "rrf_score": 2.25, "ranks": {"bm25:0": 2, "dense:0": 1}}
        ])
        self.assertEqual(fuse(self.cfg, {"bm25:0": response("A")})[0]["rrf_score"], 0.5)
        self.assertEqual(fuse(self.cfg, {"dense:0": response()}), [])

    def test_index_and_id_form_key_and_best_rank_wins(self):
        routes = {"dense:0": response("A", "A", index="old"), "bm25:0": response("A")}
        hits = fuse(self.cfg, routes)
        self.assertEqual([h["_index"] for h in hits], ["notes", "old"])
        self.assertEqual(hits[1]["ranks"], {"dense:0": 1})
        self.assertEqual(hits, fuse(self.cfg, dict(reversed(list(routes.items())))))

    def test_completion_order_does_not_change_ties_or_source(self):
        routes = {"dense:0": response("Z", "C"), "bm25:0": response("A", "C")}
        routes["dense:0"]["hits"]["hits"][1]["_source"]["title"] = "updated"
        hits = fuse(self.cfg, routes)
        self.assertEqual([h["_id"] for h in hits], ["C", "A", "Z"])
        self.assertEqual(hits[0]["_source"], {"title": "C"})
        self.assertEqual(hits, fuse(self.cfg, dict(reversed(list(routes.items())))))

    def test_invalid_or_partial_response_aborts_whole_fusion(self):
        for bad in [None, {}, {"hits": {"hits": {}}}, {"hits": {"hits": [{}]}},
                    {"hits": {"hits": [{"_index": "i", "_id": "a", "_source": None}]}},
                    {**response(), "error": {}}, {**response(), "timed_out": True},
                    {**response(), "_shards": {"failed": 1}},
                    {**response(), "terminated_early": True}]:
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                fuse(self.cfg, {"dense:0": response("A"), "bm25:0": bad})

    def test_invalid_settings_and_unknown_route(self):
        for change in [{"top_k": False}, {"rrf_k": -2}, {"weights": {}},
                       {"weights": {"bm25": 1, "dense": float("nan")}}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                fuse({**self.cfg, **change}, {"bm25:0": response()})
        with self.assertRaises(ValueError):
            fuse(self.cfg, {"other:0": response()})


if __name__ == "__main__":
    unittest.main()
