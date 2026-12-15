"""원본 DSL 보존, 접근 범위, 실패 경로와 실제 CLI 어댑터를 검증한다."""
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from gemma_es.config import ROOT
from gemma_es.demo import ACL, REF, example_config
from gemma_es.direct import DirectEngine, PROMPT, messages
from gemma_es.direct_validator import DirectError, validate_direct
from gemma_es.planner import PlanError
from gemma_es.transport import AccessDenied
from run_pilot import fixtures, run_arm
from tests import test_http_cli


class TestDirect(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(example_config(), window=50)
        self.cases = {n:(q,c) for n,q,c in fixtures(with_single=True)}
        self.q,self.c = self.cases["constraints"]
        self.e = DirectEngine(self.cfg, self.c)
        self.plan = json.loads((ROOT/"examples/direct.json").read_text(encoding="utf-8"))["constraints"]

    def test_prompt_inputs_and_examples(self):
        self.cfg["base_filters"] = ACL
        text, user = messages(self.cfg, self.q, REF)
        payload = json.loads(user)
        self.assertEqual(payload["today_kst"], "2026-12-15")
        self.assertIn("equipment_id", payload["fields"])
        for forbidden in ("tenant", "ES_AUTH", self.cfg["index"], "num_candidates", "embedding"):
            self.assertNotIn(forbidden, user)
        self.assertEqual(text, PROMPT.read_text(encoding="utf-8").strip())
        lines = text.splitlines()
        count = 0
        for i, line in enumerate(lines):
            if line.startswith("예시 "):
                validate_direct(self.cfg, line, json.loads(lines[i+1]))
                count += 1
        self.assertEqual(count, 3)

    def test_preserve_native_payload_and_wrap_acl(self):
        self.c.chat = Mock(wraps=self.c.chat)
        with patch("gemma_es.engine.resolve", side_effect=AssertionError("IR compiler called")):
            out = self.e.search(self.q, as_of=REF, user_filters=ACL, debug=True)
        self.c.chat.assert_called_once()
        self.assertEqual(out["plan"], self.plan)
        self.assertEqual([h["_id"] for h in out["hits"]],["N1","N2"])
        self.assertEqual(out["verification"],"not_requested")
        for route, body in out["requests"].items():
            self.assertEqual(body["size"], 50)
            self.assertEqual(body["timeout"],"5000ms")
            self.assertEqual(body["_source"], self.cfg["source_fields"])
            container = body["knn"]["filter"] if "knn" in body else body["query"]
            self.assertEqual(container["bool"]["filter"][0], ACL[0])
        self.assertEqual(out["requests"]["bm25:1"]["query"]["bool"],
                         {"filter":ACL,"must":[self.plan["query"]]})
        common = out["requests"]["dense:1"]["knn"]["filter"]["bool"]["filter"][1]["bool"]
        self.assertEqual(common, {k:self.plan["query"]["bool"][k] for k in ("filter","must_not")})

    def test_raw_should_stays_required_after_acl(self):
        plan = {"query":{"bool":{"should":{"match":{"body":"존재하지않는단어"}}}}}
        result = self.e.search(self.q, plan=plan, user_filters=ACL, mode="bm25", debug=True)
        self.assertEqual(result["route_counts"]["bm25:1"],0)
        self.assertTrue(result["goals"][0]["baseline_only"])
        self.assertEqual(result["status"],"partial")
        self.assertEqual(result["requests"]["bm25:1"]["query"]["bool"]["must"],[plan["query"]])

    def test_nested_pairs_not_flattened_into_dense_filter(self):
        q, client = self.cases["compare"]
        out = DirectEngine(self.cfg,client).preview(q, user_filters=ACL)
        self.assertIn("dis_max",out["plan"]["query"])
        self.assertEqual(out["requests"]["dense:1"]["knn"]["filter"]["bool"]["filter"],
                         ACL + [out["plan"]["query"]])

    def test_missing_acl_before_gemma_and_embedding(self):
        c = Mock()
        with self.assertRaises(PermissionError):
            DirectEngine(self.cfg,c).search(self.q)
        self.assertFalse(c.mock_calls)
        with self.assertRaises(PermissionError):
            run_arm(self.cfg,c,"q",self.q,REF,"direct")
        self.assertFalse(c.mock_calls)

    def test_base_and_user_acl_never_inside_generated_query(self):
        self.cfg["base_filters"] = [{"term":{"equipment_id":"EQ-18"}}]
        o = DirectEngine(self.cfg,self.c).search(self.q, user_filters=ACL, debug=True)
        self.assertFalse(o["hits"])
        for h in o["recovery_hits"]:
            self.assertEqual(h["_source"]["equipment_id"],"EQ-18")
        for r,body in o["requests"].items():
            b = body.get("query") or body["knn"]["filter"]
            self.assertEqual(b["bool"]["filter"][:2], self.cfg["base_filters"] + ACL)

    def test_saved_file_is_untrusted(self):
        c = Mock()
        for invalid in ({"query":{"regexp":{"body":".*"}}}, {"query":{"match":{"tenant":"b"}}},
                        {**self.plan,"size":200}, {"goals":[],"unresolved":[]}):
            with self.assertRaises(DirectError):
                DirectEngine(self.cfg,c).search(self.q,plan=invalid,user_filters=ACL)
        self.assertFalse(c.mock_calls)

    def test_bad_json_never_dispatched(self):
        self.c.search = Mock(wraps=self.c.search)
        for text in ('{"query":{},"query":{}}', 'not json', '{"query":{"match_all":{}}}',
                     '{"query":{"match":{"body":{"query":"a","boost":NaN}}}}'):
            self.c.chat = Mock(return_value=text)
            with self.assertRaises(PlanError):
                self.e.preview(self.q,user_filters=ACL)
            self.c.search.assert_not_called()
        self.c.chat = Mock(return_value='{"query":{"script":{"script":"secret"}}}')
        o = self.e.search(self.q,user_filters=ACL,mode="bm25")
        self.assertEqual((o["status"],o["hits"]),("fallback",[]))
        self.assertTrue(o["recovery_hits"])
        self.assertNotIn("secret",json.dumps(o))
        self.assertEqual(self.c.search.call_count,1)

    def test_pilot_fallback_logged_same_budget(self):
        self.c.chat = Mock(return_value='{"query":{"match":{"tenant":"sensitive"}}}')
        rows, diag = run_arm(self.cfg,self.c,"one",self.q,REF,"direct",user_filters=ACL)
        raw,_ = run_arm(self.cfg,self.c,"one",self.q,REF,"raw",user_filters=ACL)
        self.assertEqual(rows[0]["status"],"fallback_raw")
        self.assertEqual(rows[0]["ranked"],raw[0]["ranked"])
        self.assertEqual(rows[0]["llm_calls"],1)
        self.assertEqual(diag["rejection_code"],"text_field")
        self.assertNotIn("sensitive",json.dumps(diag))
        self.assertEqual(sum(diag["request_sizes"].values()),40)

    def test_reject_es_denial(self):
        self.c.search = Mock(side_effect=AccessDenied("denied"))
        with self.assertRaises(AccessDenied):
            run_arm(self.cfg,self.c,"q",self.q,REF,"direct",user_filters=ACL)

    def test_log_no_source_query_and_duplicate_dense(self):
        self.c.chat = Mock(return_value='{"query":{"match":{"body":"야간"}}}')
        rows,d = run_arm(self.cfg,self.c,"q",self.q,REF,"direct",user_filters=ACL)
        self.assertEqual(d["reused"],{"dense:1":"dense:0"})
        self.assertEqual(rows[0]["embedding_calls"],1)
        self.assertEqual(rows[0]["requested_slots"],40)
        self.assertEqual(rows[0]["searches"],3)
        for private in ("_source","야간","tenant","N7"):
            self.assertNotIn(private,json.dumps(d,ensure_ascii=False))

    def test_offset_limit_and_fractional_seconds(self):
        def date_clause(z):
            return {"query":{"range":{"written_at":{"lt":"2026-10-11T17:01:02.1"+z}}}}
        self.assertFalse(validate_direct(self.cfg,self.q,date_clause("+09:00")))
        for z in ("+18:01","-19:00","+23:59"):
            with self.assertRaises(DirectError):
                validate_direct(self.cfg,self.q,date_clause(z))

    def test_direct_pilot_no_dense_only(self):
        with self.assertRaises(ValueError):
            run_arm(self.cfg,self.c,"q",self.q,REF,"direct",mode="dense",user_filters=ACL)


class TestDirectLoopback(unittest.TestCase):
    # 기존 테스트 서버만 빌린다. 부모의 테스트를 중복 실행하지 않는다.
    setUp = test_http_cli.CommandTests.setUp
    tearDown = test_http_cli.CommandTests.tearDown
    cli = test_http_cli.CommandTests.cli

    def test_native_direct_cli_and_replay(self):
        self.srv.client = next(c for n,q,c in fixtures() if n=="constraints")
        p = str(Path(self.tmp.name)/"direct.json")
        self.cli("plan","--direct","--out",p)
        preview = self.cli("preview","--direct","--plan-file",p)
        self.assertEqual(self.srv.paths,["/v1/chat/completions"])
        self.assertEqual(len(preview["requests"]),4)
        o = self.cli("search","--direct","--plan-file",p,"--mode","bm25")
        self.assertEqual([h["_id"] for h in o["hits"]],["N1","N2"])
        self.assertEqual(len(self.srv.bodies),2)
        self.assertNotIn("/v1/embeddings",self.srv.paths)
        out = self.cli("search","--direct")
        self.assertEqual(out["status"],"ok")
        self.assertEqual(self.srv.paths.count("/v1/chat/completions"),2)

    def test_invalid_flags_and_invalid_model(self):
        for flags in (("--raw",),("--single",),("--verify",),("--mode","dense")):
            self.cli("search","--direct",*flags,code=2)
        self.assertEqual(self.srv.paths,[])
        self.srv.bad = True
        result = self.cli("search","--direct",code=3)
        self.assertEqual(result["status"],"fallback")
        self.assertEqual(len(self.srv.bodies),2)
