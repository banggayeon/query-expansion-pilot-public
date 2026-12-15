"""CLI → 실제 HTTP 어댑터 → 로컬 테스트 서버. 모든 외부 서비스는 대체한다."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from gemma_es.config import ROOT
from gemma_es.demo import ACL, REF, Offline, example_config, examples


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.server.paths.append(self.path)
        if self.path != "/engineer-notes-example/_mapping":
            return self.send_error(404)
        self.respond({"demo":{"mappings":{"properties":{
            "title":{"type":"text"}, "body":{"type":"text"}, "equipment_id":{"type":"keyword"},
            "written_at":{"type":"date"}, "embedding":{"type":"dense_vector","dims":3,"index":True}
        }}}})

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.paths.append(self.path)
        mock = self.server.client
        if self.path == "/v1/chat/completions":
            assert data["model"] == "gemma-4" and data["stream"] is False
            assert [x["role"] for x in data["messages"]] == ["system","user"]
            if self.server.trial:
                query = json.loads(data["messages"][1]["content"])["query"]
                case = next(v for v in examples().values() if v["query"] == query)
                mock = Offline(case)
            reply = mock.chat(*[m["content"] for m in data["messages"]])
            if self.server.bad:
                reply = "invalid"
            return self.respond({"choices":[{"finish_reason":"stop","message":{"content":reply}}]})
        if self.path == "/v1/embeddings":
            return self.respond({"data":[{"embedding":mock.embed(data["input"])}]})
        if self.path == "/engineer-notes-example/_search":
            assert set(data) <= {"query","knn","_source","track_total_hits","size","timeout"}
            self.server.bodies.append(data)
            return self.respond(mock.search(data))
        self.send_error(404)

    def respond(self, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.case = examples()["constraints"]
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.srv.client = Offline(self.case)
        self.srv.trial = False
        self.srv.paths, self.srv.bodies, self.srv.bad = [], [], False
        self.worker = threading.Thread(target=self.srv.serve_forever, args=(0.02,), daemon=True)
        self.worker.start()
        self.tmp = tempfile.TemporaryDirectory()
        self.file = Path(self.tmp.name) / "config.json"
        cfg = example_config()
        cfg.update(base_filters=ACL, require_user_filters=False)
        self.file.write_text(json.dumps(cfg), encoding="utf-8")

    def tearDown(self):
        self.srv.shutdown()
        self.worker.join()
        self.srv.server_close()
        self.tmp.cleanup()

    def cli(self, *args, code=0):
        base = f"http://127.0.0.1:{self.srv.server_port}"
        env = {k:v for k,v in os.environ.items() if k not in {"ES_AUTH","GEMMA_AUTH","EMBED_AUTH"}}
        env.update(ES_URL=base,GEMMA_CHAT_URL=base+"/v1/chat/completions",EMBED_URL=base+"/v1/embeddings")
        proc = subprocess.run([sys.executable,"-X","utf8","-B","-m","gemma_es",*args,
                               "--config",str(self.file),"--as-of",REF.isoformat()],
                              input=self.case["query"]+"\n",capture_output=True,cwd=ROOT,env=env,
                              encoding="utf-8",timeout=15)
        self.assertEqual(proc.returncode, code, proc.stderr + proc.stdout[:300])
        return json.loads(proc.stdout) if proc.stdout else None

    def test_trial_calls_only_chat(self):
        self.srv.trial = True
        o = self.cli("trial")
        self.assertFalse(o["issues"])
        self.assertEqual(self.srv.paths, ["/v1/chat/completions"] * 3)
        self.assertEqual(o["cases"]["compare"]["goal_count"], 2)
        self.assertTrue(all(c["scope_check"] for c in o["cases"].values()))
        self.srv.bad = True
        self.assertEqual(len(self.cli("trial", code=3)["issues"]), 3)

    def test_read_only_probe(self):
        probe = self.cli("probe")
        self.assertTrue(probe["mapping_ok"] and probe["connections_ok"])
        self.assertEqual(probe["candidates"], 2)
        self.assertEqual(self.srv.paths.count("/v1/chat/completions"),1)
        self.assertEqual(self.srv.paths.count("/v1/embeddings"),2)
        self.assertEqual(len(self.srv.bodies),4)
        self.assertEqual(len(self.srv.paths),8)
        self.assertNotIn("body",json.dumps(probe))
        for b in self.srv.bodies:
            flt = b["knn"]["filter"]["bool"]["filter"] if "knn" in b else b["query"]["bool"]["filter"]
            self.assertEqual(flt[0], ACL[0])

    def test_plan_preview_replay(self):
        path = str(self.file.with_name("plan.json"))
        self.cli("plan","--out",path)
        self.assertEqual(self.srv.paths, ["/v1/chat/completions"])
        preview = self.cli("preview","--plan-file",path)
        self.assertEqual(len(preview["requests"]),4)
        self.assertEqual(len(self.srv.paths),1)
        result = self.cli("search","--plan-file",path)
        self.assertEqual([h["_id"] for h in result["hits"]], ["N1","N2"])
        self.assertEqual(self.srv.paths.count("/v1/chat/completions"),1)
        self.assertNotIn("requests", result)

    def test_bm25_only(self):
        self.assertTrue(self.cli("check","--mode","bm25")["mapping_ok"])
        self.assertEqual(self.cli("search","--mode","bm25")["status"],"ok")
        self.assertNotIn("/v1/embeddings", self.srv.paths)
        self.assertEqual(len(self.srv.bodies),2)

    def test_invalid_plan_exit_code(self):
        self.srv.bad = True
        result = self.cli("search",code=3)
        self.assertEqual(result["status"],"fallback")
        self.assertTrue(result["recovery_hits"])
        self.assertEqual(len(self.srv.bodies),2)

    def test_optional_verify_cli(self):
        from run_pilot import fixtures
        self.case = examples()["negation"]
        self.srv.client = next(c for n,q,c in fixtures() if n=="negation")
        r = self.cli("search","--verify")
        self.assertEqual(r["verification"],"reviewed")
        self.assertEqual(r["hits"][1]["_id"],"R2")
        self.assertEqual(r["checked_hits"][-1]["_id"],"R2")
        self.assertEqual(r["check"]["calls"],1)
        self.assertEqual(self.srv.paths.count("/v1/chat/completions"),2)

    def test_pilot_input_via_loopback(self):
        from run_pilot import fixtures
        from pilot.evaluate import load_gold, evaluate
        self.case=examples()["negation"]
        self.srv.client=next(c for name,q,c in fixtures() if name=="negation")
        cfg=json.loads(self.file.read_text(encoding="utf8"))
        cfg["window"]=50
        self.file.write_text(json.dumps(cfg),encoding="utf8")
        loc=Path(self.tmp.name)
        questions=loc/"input.jsonl"
        questions.write_text(json.dumps(dict(qid="q",query=self.case["query"])),encoding="utf8")
        base=f"http://127.0.0.1:{self.srv.server_port}"
        env={k:v for k,v in os.environ.items() if k not in {"ES_AUTH","GEMMA_AUTH","EMBED_AUTH"}}
        env.update(ES_URL=base,GEMMA_CHAT_URL=base+"/v1/chat/completions",EMBED_URL=base+"/v1/embeddings")
        dest=loc/"output"
        p=subprocess.run([sys.executable,"-B","run_pilot.py","--input",str(questions),
            "--out",str(dest),"--config",str(self.file),"--as-of",REF.isoformat(),
            "--include-single","--verify","--check-depth","20"],cwd=ROOT,
            capture_output=True,env=env,encoding="utf8",timeout=20)
        self.assertEqual(p.returncode,0,p.stderr)
        rows=[json.loads(x) for x in (dest/"runs.jsonl").read_text(encoding="utf8").splitlines()]
        self.assertEqual([r["system"] for r in rows],["raw","single","planned","planned_checked"])
        self.assertEqual(sum(r["searches"] for r in rows[:3]),len(self.srv.bodies))
        self.assertEqual(sum(b["size"] for b in self.srv.bodies),120)
        self.assertEqual(rows[-1]["check_status"],"reviewed")
        self.assertEqual(rows[-1]["ranked"][0],"demo/R1")
        self.assertEqual(rows[-1]["ranked"][-1],"demo/R2")
