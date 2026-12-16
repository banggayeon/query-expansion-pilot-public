"""v2 운영 경로와 생성 전략 통제 비교를 독립적으로 검증한다."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

from gemma_es.config import ROOT
from gemma_es.demo import example_config, REF, ACL
from gemma_es.transport import AccessDenied
from pilot.controlled import ARMS, compare_query
from pilot.evaluate import evaluate, load_gold
from run_pilot import allocate, fixtures, run_arm
from tests import test_http_cli


class Controlled(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(example_config(),window=50)
        self.cases = {name:(q,c) for name,q,c in fixtures(with_single=True)}

    def run_case(self, name="constraints", hybrid=True, pool=40, acl=ACL):
        q,c = self.cases[name]
        return {(mode, row["system"]):(row, trace) for mode,row,trace in
                compare_query(self.cfg,c,name,q,REF,acl,pool=pool,k=min(pool,10),
                              hybrid=hybrid,offline=True,allocate=allocate)}

    def test_control_no_baseline_or_dense_mixing(self):
        _,c = self.cases["constraints"]
        c.chat = Mock(wraps=c.chat)
        c.search = Mock(wraps=c.search)
        c.embed = Mock(side_effect=AssertionError("embedding"))
        out = self.run_case(hybrid=False)
        self.assertEqual(c.chat.call_count,3)
        self.assertEqual(c.search.call_count,4)
        for system in ARMS:
            row, diag = out["bm25",system]
            self.assertEqual(row["requested_slots"],40)
            self.assertEqual(row["searches"],1)
            self.assertEqual(diag["request_sizes"], {("bm25:0" if system=="raw" else "bm25:1"):40})
            self.assertEqual(row["embedding_calls"],0)
            if system != "raw":
                self.assertEqual(row["candidates"], ["demo/N1","demo/N2"])
        self.assertNotEqual(out["bm25","raw"][0]["candidates"],out["bm25","direct"][0]["candidates"])

    def test_same_plan_and_same_dense_list_across_systems(self):
        q,c = self.cases["compare"]
        c.chat, c.embed, c.search = (Mock(wraps=m) for m in (c.chat,c.embed,c.search))
        out = self.run_case("compare",pool=41)
        self.assertEqual(c.chat.call_count,3)
        c.embed.assert_called_once_with(q)
        self.assertEqual(c.search.call_count,11)
        self.assertEqual(len(out),8)
        self.assertEqual(out["bm25","planned"][1]["request_sizes"],{"bm25:1":21,"bm25:2":20})
        self.assertEqual(out["hybrid","planned"][1]["request_sizes"],{"bm25:1":11,"bm25:2":10,"dense:0":20})
        for field, fn in (("chat",c.chat),("embed",c.embed),("search",c.search)):
            self.assertEqual(sum(x["physical_calls"][field] for _,x in out.values()),fn.call_count)
        for row, d in out.values():
            self.assertEqual(row["requested_slots"],41)
            self.assertEqual(len(row["candidates"]),len(set(row["candidates"])))
            self.assertLessEqual(len(row["ranked"]),10)
            self.assertLessEqual(len(row["candidates"]), row["returned_slots"])
            self.assertNotIn("demo/N7",row["candidates"])
            if d["mode"]=="hybrid":
                self.assertEqual(d["request_sizes"]["dense:0"],20)
                self.assertEqual(d["before_dense"],[])
                self.assertEqual(row["ranked"],out["hybrid","raw"][0]["ranked"])
        dense = [call.args[0] for call in c.search.call_args_list if "knn" in call.args[0]]
        self.assertEqual(len(dense),1)
        self.assertEqual(dense[0]["knn"]["k"],20)
        self.assertEqual(dense[0]["knn"]["filter"]["bool"]["filter"],ACL)
        self.assertEqual(out["bm25","direct"][0]["candidates"],[])

    def test_identical_goals_dedup_after_removing_raw(self):
        _, c = self.cases["constraints"]
        old = c.chat
        def chat(system,user):
            if json.loads(user).get("max_goals")==3:
                goals = [dict(need=f"goal {i}", scope={}, rank={"match":"온도","boost":b},verify=[])
                         for i,b in enumerate([1,1.0])]
                return json.dumps(dict(goals=goals,unresolved=[]))
            return old(system,user)
        c.chat=chat
        row,log=self.run_case(hybrid=False)["bm25","planned"]
        self.assertEqual(log["reused"],{"bm25:2":"bm25:1"})
        self.assertEqual(log["request_sizes"],{"bm25:1":40})
        self.assertEqual(row["searches"],1)

    def test_generated_query_equal_to_raw_receives_own_budget(self):
        q,c = self.cases["constraints"]
        old = c.chat
        def chat(system,user):
            if json.loads(user).get("output") == "es_query":
                return json.dumps({"query":{"multi_match":{"fields":["title^1.6","body^1.0"],
                                                              "type":"best_fields","operator":"or","query":q}}})
            return old(system,user)
        c.chat=chat
        out = self.run_case(hybrid=False)
        self.assertEqual(out["bm25","direct"][1]["request_sizes"],{"bm25:1":40})
        self.assertEqual(out["bm25","direct"][0]["ranked"],out["bm25","raw"][0]["ranked"])

    def test_invalid_direct_cannot_earn_fallback_or_dense_credit(self):
        _,c = self.cases["constraints"]
        old = c.chat
        c.chat = lambda s,u: '{"query":{"script":{"script":"private"}}}' if "es_query" in u else old(s,u)
        out = self.run_case()
        for mode in ("bm25","hybrid"):
            row,diag = out[mode,"direct"]
            self.assertEqual((row["status"],row["candidates"],row["searches"]),("partial",[],0))
            self.assertEqual(diag["plan_failure"],"operator")
            self.assertNotIn("private",json.dumps(diag))
            self.assertTrue(out[mode,"single"][0]["candidates"])

    def test_empty_vs_failed_search(self):
        _,c = self.cases["constraints"]
        old = c.search
        def search(body):
            if '"must_not": {"multi_match":' in json.dumps(body):
                raise RuntimeError("bad query")
            return old(body)
        c.search = search
        out = self.run_case()
        for mode in ("bm25","hybrid"):
            row,log=out[mode,"direct"]
            self.assertFalse(row["ranked"])
            self.assertEqual(log["issues"],{"bm25:1":"RuntimeError"})
            self.assertIsNone(log["plan_failure"])
            self.assertEqual(row["status"],"partial")

    def test_access_denied_no_fallback(self):
        _,c=self.cases["constraints"]
        c.chat=Mock(side_effect=AccessDenied("denied"))
        with self.assertRaises(AccessDenied):
            self.run_case()
        self.assertEqual(c.chat.call_count,1)

    def test_preflight_budget_and_acl(self):
        _,c = self.cases["constraints"]
        c.chat,c.embed,c.search = Mock(),Mock(),Mock()
        with self.assertRaises(PermissionError):
            self.run_case(acl=[])
        with self.assertRaises(ValueError):
            self.run_case(pool=4)
        for method in (c.chat,c.embed,c.search):
            method.assert_not_called()

    def test_service_direct_and_single_same_physical_budget(self):
        q,c = self.cases["constraints"]
        for mode in ("bm25","hybrid"):
            rows = {}
            for arm in ARMS:
                result,trace=run_arm(self.cfg,c,"q",q,REF,arm,mode=mode,user_filters=ACL,verify=False)
                self.assertEqual(result[0]["requested_slots"],40)
                self.assertEqual(result[0]["llm_calls"],int(arm!="raw"))
                rows[arm]=trace
            self.assertEqual(rows["direct"]["request_sizes"],rows["single"]["request_sizes"])

    def test_cli_comparable_report(self):
        gold=load_gold(ROOT/"examples/pilot_gold.jsonl",10)
        with tempfile.TemporaryDirectory() as tmp:
            for profile, options in (("controlled",["--controlled"]),
                                     ("v2",["--include-single","--include-direct","--verify"])):
                dest=Path(tmp)/profile
                subprocess.run([sys.executable,"-B","run_pilot.py","--demo","--mode","hybrid",
                                "--out",str(dest),*options],cwd=ROOT,check=True,capture_output=True)
                folders = [dest] if profile=="v2" else [dest/"bm25",dest/"hybrid"]
                for folder in folders:
                    rows=evaluate(gold, folder/"runs.jsonl","raw",40,10)
                    self.assertEqual(len(rows),15 if profile=="v2" else 12)
                    self.assertEqual({x["system"] for x in rows},
                                     set(ARMS) | ({"planned_checked"} if profile=="v2" else set()))
                    raw=(folder/"diagnostics.jsonl").read_text(encoding="utf8")
                    for forbidden in ("온도 알람","_source","tenant","demo/N7"):
                        self.assertNotIn(forbidden,raw)
                    self.assertTrue(all(r["requested_slots"]==40 for r in rows))


class ControlledHTTP(unittest.TestCase):
    setUp=test_http_cli.CommandTests.setUp
    tearDown=test_http_cli.CommandTests.tearDown

    def test_input_path_no_demo_with_actual_http_adapter(self):
        self.srv.client=next(c for n,q,c in fixtures(with_single=True) if n=="constraints")
        tmp=Path(self.tmp.name)
        q=tmp/"questions.jsonl"
        q.write_text(json.dumps({"qid":"one","query":self.case["query"]}),encoding="utf-8")
        base=f"http://127.0.0.1:{self.srv.server_port}"
        env={k:v for k,v in os.environ.items() if k not in {"ES_AUTH","GEMMA_AUTH","EMBED_AUTH"}}
        env.update(ES_URL=base,GEMMA_CHAT_URL=base+"/v1/chat/completions",EMBED_URL=base+"/v1/embeddings")
        subprocess.run([sys.executable,"-B","run_pilot.py","--input",str(q),"--out",str(tmp/"out"),
                        "--as-of",str(REF),"--config",str(self.file),"--pool-k","10","--k","4",
                        "--controlled","--mode","hybrid"],cwd=ROOT,check=True,env=env,capture_output=True,timeout=20)
        self.assertEqual(self.srv.paths.count("/v1/chat/completions"),3)
        self.assertEqual(self.srv.paths.count("/v1/embeddings"),1)
        self.assertEqual(len(self.srv.bodies),9)
        for b in self.srv.bodies:
            obj=b.get("query") or b["knn"]["filter"]
            self.assertEqual(obj["bool"]["filter"][0],ACL[0])
        for mode in ("bm25","hybrid"):
            out=(tmp/"out"/mode/"runs.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(out),4)
            self.assertTrue(all(json.loads(r)["requested_slots"]==10 for r in out))
