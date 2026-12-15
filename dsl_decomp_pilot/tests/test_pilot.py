import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

from gemma_es.config import ROOT
from gemma_es.demo import REF, ACL, example_config
from gemma_es.engine import SearchEngine
from gemma_es.transport import AccessDenied
from pilot.evaluate import evaluate, load_gold
from run_pilot import fixtures, run_arm, read_input


class IntegratedPilot(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(example_config(), window=50)
        self.cases = {n:(q,c) for n,q,c in fixtures()}

    def execute(self, name, arm="planned", **kwargs):
        q,c = self.cases[name]
        return run_arm(self.cfg,c,name,q,REF,arm,user_filters=ACL,offline=True,**kwargs)

    def test_actual_sizes(self):
        for name, expected in [("constraints",4),("compare",6),("negation",4)]:
            c = self.cases[name][1]
            c.search = Mock(wraps=c.search)
            rows, log = self.execute(name)
            sizes = [call.args[0]["size"] for call in c.search.call_args_list]
            self.assertEqual((len(sizes),sum(sizes)),(expected,40))
            self.assertEqual(sorted(sizes), sorted(log["request_sizes"].values()))
            self.assertEqual(rows[0]["returned_slots"],sum(log["returned"].values()))
            for call in c.search.call_args_list:
                b = call.args[0]
                if "knn" in b:
                    self.assertEqual(b["knn"]["k"], b["size"])
                    self.assertEqual(b["knn"]["filter"]["bool"]["filter"][0], ACL[0])
                else:
                    self.assertEqual(b["query"]["bool"]["filter"][0], ACL[0])

    def test_common_goal_dedup(self):
        q,c = self.cases["constraints"]
        g=c.case["plan"]["goals"][0]
        g.update(need=q, scope={})
        c.search = Mock(wraps=c.search)
        rows,log=self.execute("constraints",mode="dense")
        self.assertEqual(log["reused"], {"dense:1":"dense:0"})
        self.assertEqual(rows[0]["searches"],1)
        self.assertEqual(c.search.call_count,1)

    def test_acl_failure_before_chat(self):
        c=Mock()
        with self.assertRaises(PermissionError):
            run_arm(self.cfg,c,"a","온도 기록",REF,"planned")
        self.assertFalse(c.mock_calls)

    def test_access_denied_never_returns_fallback(self):
        c=self.cases["negation"][1]
        c.chat=Mock(side_effect=AccessDenied("no"))
        c.search=Mock()
        with self.assertRaises(AccessDenied):
            self.execute("negation")
        c.search.assert_not_called()

    def test_single_rejects_multi(self):
        rows, log = self.execute("compare", "single")
        self.assertEqual(rows[0]["status"],"fallback_raw")
        self.assertEqual(log["plan_failure"],"PlanError")
        self.assertEqual(rows[0]["ranked"],self.execute("compare","raw")[0][0]["ranked"])

    def test_cross_field_warning_and_fix(self):
        _,c=self.cases["compare"]
        c.index.docs=[dict(c.index.docs[0],title="펌프",body="진동")]
        engine=SearchEngine(self.cfg,c)
        g=dict(need="펌프 진동",scope={"match":"펌프 진동","operator":"and"},rank={},verify=[])
        def search():
            return engine.search("펌프 진동",as_of=REF,user_filters=ACL,mode="bm25",
                                 plan=dict(goals=[g],unresolved=[]))
        out=search()
        self.assertEqual(out["warnings"][0]["code"],"same_field_and")
        self.assertFalse(out["hits"])
        g["scope"]={"must":[{"match":"펌프"},{"match":"진동"}]}
        self.assertEqual(len(search()["hits"]),1)

    def test_count_failed_embedding_without_es(self):
        self.cases["constraints"][1].embed=Mock(side_effect=TimeoutError())
        rows, log = self.execute("constraints")
        self.assertEqual(rows[0]["searches"],2)
        self.assertEqual(rows[0]["embedding_calls"],2)
        self.assertEqual(len(log["issues"]),2)
        self.assertEqual(rows[0]["status"],"partial")

    def test_missing_source(self):
        self.cfg["source_fields"]=["body.raw"]
        rows, log=self.execute("negation",verify=True)
        self.assertTrue(any(w["code"]=="empty_source" for w in log["warnings"]))
        self.assertEqual(log["check"]["calls"],0)
        self.assertEqual(rows[0]["ranked"],rows[1]["ranked"])

    def test_no_gold_or_acl_in_input(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"input.jsonl"
            for key in ["sets","user_filters","system"]:
                path.write_text(json.dumps(dict(qid="q",query="문제",**{key:[]})),encoding="utf8")
                with self.assertRaises(ValueError):
                    list(read_input(path))

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"batch"
            subprocess.run([sys.executable,"-B","run_pilot.py","--demo","--verify",
                           "--out",str(path)],cwd=ROOT,capture_output=True,check=True)
            rows=evaluate(load_gold(ROOT/"examples/pilot_gold.jsonl",10),path/"runs.jsonl","raw",40,10)
            self.assertEqual(len(rows),9)
            self.assertTrue(all(r["hit"] for r in rows))
            self.assertEqual({r["system"]:r["conflict"] for r in rows if r["qid"]=="negation"},
                             {"raw":1,"planned":1,"planned_checked":0})
            raw=(path/"diagnostics.jsonl").read_text(encoding="utf8")
            self.assertNotIn("리셋 성공",raw)
            self.assertNotIn("_source",raw)
            self.assertNotIn("demo/N7",(path/"runs.jsonl").read_text(encoding="utf8"))
