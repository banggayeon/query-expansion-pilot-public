"""표준 라이브러리 로컬 서버에만 연결하는 통합 테스트."""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import TestCase
from unittest.mock import patch

from gemma_es import load_config, SearchEngine
from gemma_es.config import ROOT
from gemma_es.demo import examples


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, body))
        if self.path == "/v1/chat/completions":
            data = {"choices": [{"message": {"content": json.dumps(examples()[0]["plan"])}}]}
        elif self.path == "/v1/embeddings":
            data = {"data": [{"embedding": [0.1, 0.2, 0.3]}]}
        elif self.path == "/engineer-notes-example/_search":
            ids = ["A", "B"] if "knn" in body else ["C", "A"]
            data = {"timed_out": False, "_shards": {"failed": 0},
                    "hits": {"hits": [{"_id": k, "_index": "example", "_source": {"body": k}}
                                      for k in ids]}}
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())


class TestLocalPipeline(TestCase):
    def test_end_to_end(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            server.calls = []
            worker = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
            worker.start()
            base = f"http://127.0.0.1:{server.server_port}"
            env = {"GEMMA_CHAT_URL": base + "/v1/chat/completions",
                   "EMBED_URL": base + "/v1/embeddings", "ES_URL": base}
            cfg = load_config(ROOT / "config.example.json")
            cfg.update(vector_dims=3, require_user_filters=True)
            acl = {"term": {"tenant": "sample"}}
            try:
                with patch.dict(os.environ, env, clear=True):
                    out = SearchEngine(cfg).search(examples()[0]["query"], user_filters=[acl])
            finally:
                server.shutdown()
                worker.join()
        self.assertEqual(out["hits"][0]["_id"], "A")
        self.assertEqual(out["hits"][0]["ranks"], {"bm25:0": 2, "dense:0": 1, "dense:1": 1})
        self.assertEqual(len(server.calls), 6)
        self.assertEqual(sum(p.endswith("/chat/completions") for p, _ in server.calls), 1)
        self.assertEqual(sum(p.endswith("/embeddings") for p, _ in server.calls), 2)
        for path, body in server.calls:
            if path.endswith("/_search"):
                if "knn" in body:
                    self.assertEqual(body["knn"]["query_vector"], [0.1, 0.2, 0.3])
                    self.assertIn(acl, body["knn"]["filter"]["bool"]["filter"])
                else:
                    self.assertIn(acl, body["query"]["bool"]["filter"])
