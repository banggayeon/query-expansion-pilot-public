import json
import unittest
from copy import deepcopy
from unittest.mock import Mock

from gemma_es.demo import demo, examples
from gemma_es.transport import AccessDenied
from gemma_es.verify import verify_candidates


class VerifyTests(unittest.TestCase):
    def setUp(self):
        self.r = demo("negation", debug=True)
        self.q = examples()["negation"]["query"]
        self.before = deepcopy(self.r)

    @staticmethod
    def reply(system, user):
        rows = []
        for item in json.loads(user)["items"]:
            text = item["fields"]["body"]
            v = ("contradicted" if "리셋 성공" in text else
                 "supported" if "보드 교체 해결" in text else "unknown")
            check = dict(verdict=v, quote=text if v != "unknown" else "",
                         field="body" if v != "unknown" else "")
            rows.append(dict(id=item["id"], checks=[check]))
        return json.dumps(dict(items=rows), ensure_ascii=False)

    def check(self, chat, **kwargs):
        return verify_candidates(self.r, self.q, chat, text_fields={"body": 1.0}, **kwargs)

    def test_rank_scope_and_quotes(self):
        chat = Mock(side_effect=self.reply)
        result = self.check(chat)
        self.assertEqual(self.r, self.before)
        self.assertEqual(result["calls"], 1)
        self.assertEqual(result["issues"], [])
        self.assertEqual([h["_id"] for h in result["ranked"]], ["R1", "N2", "N1", "R2"])
        self.assertEqual(result["original"], self.r["hits"])
        self.assertEqual([d["checks"][0]["verdict"] for d in result["decisions"]],
                         ["supported", "contradicted", "unknown", "unknown"])
        sent = json.loads(chat.call_args.args[1])["items"]
        self.assertTrue(all(set(item["fields"]) == {"body"} for item in sent))
        self.assertEqual(len(sent), len(self.r["hits"]))

    def test_no_verify(self):
        self.r = demo("constraints", debug=True)
        self.assertEqual(self.check(None)["calls"], 0)

    def test_invalid_quote(self):
        out = self.check(lambda s, u: self.reply(s, u).replace("리셋 성공", "무관한 인용문"))
        self.assertTrue(out["issues"])
        self.assertEqual(out["ranked"], self.r["hits"])
        self.assertTrue(all(d["checks"][0]["verdict"] == "unknown" for d in out["decisions"]))

    def test_failure_preserves_order(self):
        chat = Mock(side_effect=[self.reply("", json.dumps({"items":[
            {"id":1, "fields":self.r["hits"][0]["_source"]},
            {"id":2, "fields":self.r["hits"][1]["_source"]}]})), TimeoutError("private")])
        out = self.check(chat, batch_size=2)
        self.assertEqual(out["calls"], 2)
        self.assertEqual(out["ranked"], self.r["hits"])
        self.assertNotIn("private", str(out["issues"]))

    def test_unauthorized(self):
        for exc in [PermissionError(), AccessDenied()]:
            with self.assertRaises(type(exc)):
                self.check(Mock(side_effect=exc))

    def test_limited_and_unknown(self):
        out = self.check(self.reply, batch_size=1, max_calls=1)
        self.assertEqual(out["calls"], 1)
        self.assertIn("budget_exhausted", out["issues"])
        self.assertEqual(out["decisions"][1]["checks"][0]["verdict"], "unknown")

    def test_missing_fields_and_nested_source(self):
        self.r["hits"][1]["_source"]["body"] = "가" * 3001
        out = self.check(self.reply)
        self.assertIn("fields_unavailable_or_too_long", out["issues"])
        self.assertEqual(out["ranked"], self.r["hits"])
        out = verify_candidates(self.r, self.q, None, text_fields=["body.child"])
        self.assertEqual(out["calls"], 0)

    def test_multiple_goals(self):
        self.r["plan"]["goals"].append(dict(need="서로 다른 목적", verify=[]))
        self.r["hits"][1]["goals"]["g2"] = {}
        self.assertEqual(self.check(self.reply)["ranked"], self.r["hits"])

    def test_alignment(self):
        out = self.check(lambda s,u: self.reply(s,u).replace('"id": 2', '"id": 1'))
        self.assertTrue(out["issues"])
        self.assertEqual(out["ranked"], self.r["hits"])
