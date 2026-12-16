"""v2 서비스 경로의 반례와 v3에서 수정한 평가 동작을 함께 검사한다."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from gemma_es import engine
from gemma_es.config import ROOT
from gemma_es.demo import ACL, REF, example_config
from gemma_es.fusion import fuse
from pilot.evaluate import evaluate, load_gold, summaries
from pilot.fuse import combine
from run_pilot import fixtures, run_arm


def score(rows, pool=40, k=10):
    gold = load_gold(ROOT / "examples/pilot_gold.jsonl", k)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "runs.jsonl"
        path.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
        return evaluate(gold, path, rows[0]["system"], pool, k)


class Observations(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(example_config(), window=50)
        self.cases = {name: (q, client) for name, q, client in fixtures()}

    def arm(self, name, arm="planned", **options):
        query, client = self.cases[name]
        return run_arm(self.cfg, client, name, query, REF, arm,
                       offline=True, user_filters=ACL, **options)

    def test_fallback_can_score_every_hit_without_verification(self):
        rows = []
        for name, (_, client) in self.cases.items():
            client.chat = Mock(return_value="INVALID")
            pair, trace = self.arm(name, verify=True)
            self.assertEqual(trace["check"]["calls"], 0)
            self.assertEqual(pair[1]["check_status"], "not_run")
            rows.extend(pair)
        overall = [s for s in summaries(score(rows), 40, 10) if s["group"] == "__ALL__"]
        self.assertEqual(len(overall), 2)
        for s in overall:
            self.assertEqual((s["hit@10"], s["n_fallback"], s["n_check_incomplete"]), (1, 3, 0))

    def test_fallback_masks_route_failure(self):
        client = self.cases["constraints"][1]
        client.chat = Mock(return_value="INVALID")
        client.embed = Mock(side_effect=TimeoutError)
        (row,), trace = self.arm("constraints")
        self.assertIn("dense:0", trace["issues"])
        self.assertEqual(row["status"], "fallback_raw")
        self.assertTrue({"demo/N1", "demo/N2"} <= set(row["ranked"]))

    def test_equal_queries_split_budget(self):
        q, client = self.cases["constraints"]
        client.case["plan"]["goals"][0].update(need=q, scope={}, rank={"match": q})
        opts = dict(mode="bm25", pool=4, k=4)
        (raw,), _ = self.arm("constraints", "raw", **opts)
        (planned,), trace = self.arm("constraints", **opts)
        self.assertEqual(trace["request_sizes"], {"bm25:0": 2, "bm25:1": 2})
        self.assertEqual(raw["ranked"], ["demo/N3", "demo/N1", "demo/N2", "demo/N4"])
        self.assertEqual(planned["ranked"], raw["ranked"][:2])

    def test_raw_contributes_even_when_ok(self):
        _, client = self.cases["constraints"]
        client.case["plan"]["goals"][0].update(scope={}, rank={"match": "야간", "field": "body"})
        (row,), trace = self.arm("constraints", "single", mode="bm25")
        self.assertEqual(trace["goals"][0]["own_count"], 1)
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["ranked"][:3], ["demo/N1", "demo/N3", "demo/N2"])

        single = dict(need="진동", scope={}, rank={"match": "진동"}, verify=[])
        result = engine.SearchEngine(dict(self.cfg, top_k=1), client).search(
            "온도", mode="bm25", as_of=REF, user_filters=ACL,
            plan=dict(goals=[single], unresolved=[]))
        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["goals"][0]["baseline_only"])
        self.assertEqual(result["hits"][0]["_id"], "H1")
        self.assertEqual(result["hits"][0]["goals"]["g1"]["ranks"], {"bm25:0": 1})

    def test_review_can_remove_a_goal_from_final_k(self):
        _, client = self.cases["compare"]
        original = client.chat

        def fake_review(system, user):
            data = json.loads(user)
            if "items" not in data:
                return original(system, user)
            rows = []
            for item in data["items"]:
                decision = (dict(verdict="contradicted", field="body", quote=item["fields"]["body"])
                            if item["goal"] == "g2" else dict(verdict="unknown", field="", quote=""))
                rows.append(dict(id=item["id"], checks=[decision]))
            return json.dumps(dict(items=rows))

        client.chat = fake_review
        (before, after), _ = self.arm("compare", k=2, verify=True)
        self.assertEqual(before["ranked"], ["demo/V1", "demo/H1"])
        self.assertEqual(after["ranked"], ["demo/V1", "demo/R1"])
        self.assertEqual((after["status"], after["check_status"]), ("ok", "reviewed"))

    def test_unknown_status_is_rejected_on_legacy_rows(self):
        rows = [self.arm(n, "raw")[0][0] for n in self.cases]
        rows[0]["status"] = "unexpected"
        with self.assertRaisesRegex(ValueError, "잘못된 상태"):
            score(rows, 40, 10)

    def test_same_embedding_text_with_three_scopes(self):
        q, client = self.cases["compare"]
        for goal in client.case["plan"]["goals"]:
            goal["need"] = q
        client.embed = Mock(wraps=client.embed)
        with patch.object(engine, "resolve", wraps=engine.resolve) as resolve:
            (row,), _ = self.arm("compare")
        self.assertEqual(resolve.call_count, 3)
        self.assertEqual({c.args[0] for c in client.embed.call_args_list}, {q})
        self.assertEqual((row["llm_calls"], row["embedding_calls"], row["searches"]), (1, 3, 6))

    def test_incomplete_sdk_metadata(self):
        client = self.cases["constraints"][1]
        search = client.search
        client.search = lambda body: {"hits": search(body)["hits"]}
        self.assertEqual(self.arm("constraints")[0][0]["status"], "ok")

    def test_tie_breakers_match_live(self):
        def response(doc):
            return {"hits": {"hits": [{"_index": "demo", "_id": doc, "_source": {}}]}}

        live = fuse(self.cfg, {"bm25:1": response("Z"), "dense:1": response("A")})
        replay = next(r for r in combine([["Z", 1]], [["A", 1]]) if r["system"] == "rrf")
        self.assertEqual([h["_id"] for h in live], ["A", "Z"])
        self.assertEqual(replay["ranked"], [h["_id"] for h in live])


if __name__ == "__main__":
    unittest.main()
