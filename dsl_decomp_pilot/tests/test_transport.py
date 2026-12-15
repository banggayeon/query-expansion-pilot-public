"""외부 서버 없이 로컬 HTTP 요청과 실패 동작 검증."""

import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from gemma_es.transport import AccessDenied, Clients


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        data = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self.server.calls.append((self.command, self.path, self.headers.get("Authorization"),
                                  json.loads(data) if data else None))
        status, payload = self.server.reply
        self.send_response(status)
        if status == 307:
            self.send_header("Location", "/redirected")
        self.end_headers()
        self.wfile.write(payload if isinstance(payload, bytes) else json.dumps(payload).encode())

    do_POST = do_GET


class TestTransport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
        thread = threading.Thread(target=cls.server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        cls.addClassCleanup(cls.server.server_close)
        cls.addClassCleanup(cls.server.shutdown)

    def setUp(self):
        self.server.calls = []
        self.server.reply = 200, {"choices": [{"message": {"content": "결과"}}]}
        self.cfg = {
            "index": "kb-1", "vector_dims": 2, "timeout_seconds": 3,
            "endpoints": {
                "chat": {"model": "gemma-4", "url_env": "GEMMA_CHAT_URL",
                         "auth_env": "GEMMA_AUTH", "extra": {"response_format": {"type": "json_object"}}},
                "embedding": {"model": "local", "url_env": "EMBED_URL", "auth_env": "EMBED_AUTH"},
                "es": {"url_env": "ES_URL", "auth_env": "ES_AUTH"},
            },
        }
        self.client = Clients(self.cfg)
        base = f"http://127.0.0.1:{self.server.server_port}"
        env = patch.dict(os.environ, {
            "GEMMA_CHAT_URL": base + "/v1/chat/completions", "GEMMA_AUTH": "Bearer secret",
            "EMBED_URL": base + "/v1/embeddings", "ES_URL": base + "/prefix/", "ES_AUTH": "ApiKey abc",
            "HTTP_PROXY": base + "/bad-proxy",
        }, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def test_chat(self):
        del os.environ["ES_URL"]
        self.assertEqual(self.client.chat("역할", "질문"), "결과")
        self.assertEqual(self.server.calls, [
            ("POST", "/v1/chat/completions", "Bearer secret", {
                "model": "gemma-4", "temperature": 0, "max_tokens": 1800, "stream": False,
                "messages": [{"role": "system", "content": "역할"}, {"role": "user", "content": "질문"}],
                "response_format": {"type": "json_object"},
            }),
        ])
        with self.assertRaisesRegex(RuntimeError, "ES_URL"):
            self.client.mapping()

    def test_no_reserved_overrides(self):
        for key in ("model", "messages", "stream", "input"):
            self.cfg["endpoints"]["chat"]["extra"] = {key: "override"}
            with self.assertRaises(RuntimeError):
                self.client.chat("", "")
        self.assertEqual(self.server.calls, [])

    def test_embedding(self):
        self.server.reply = 200, {"data": [{"embedding": [0, 0.6]}]}
        self.assertEqual(self.client.embed("query: 질문"), [0.0, 0.6])
        self.assertEqual(self.server.calls, [("POST", "/v1/embeddings", None,
                                             {"model": "local", "input": "query: 질문"})])
        for vector in ([], [1], [1, 2, 3], [True, 1], ["1", 1], [float("nan"), 1], [0, 0]):
            self.server.reply = 200, {"data": [{"embedding": vector}]}
            with self.subTest(vector=vector), self.assertRaises(RuntimeError):
                self.client.embed("질문")

    def test_es(self):
        for method, suffix, response in (
            (self.client.version, "/", {"version": {"number": "8.17.0"}}),
            (self.client.mapping, "/kb-1/_mapping", {"kb-1": {"mappings": {"properties": {}}}}),
        ):
            self.server.reply = 200, response
            self.assertEqual(method(), response)
            self.assertEqual(self.server.calls[-1], ("GET", "/prefix" + suffix, "ApiKey abc", None))
        response = {"timed_out": False, "_shards": {"failed": 0}, "hits": {"hits": [{"_id": "a"}]}}
        body = {"size": 1, "query": {"match_all": {}}}
        self.server.reply = 200, response
        self.assertEqual(self.client.search(body), response)
        self.assertEqual(self.server.calls[-1], ("POST", "/prefix/kb-1/_search", "ApiKey abc", body))
        for invalid in ({"_shards": {"failed": 1}}, {"timed_out": True}, {"terminated_early": True},
                        {"error": {}}, {"hits": {}}, {"hits": {"hits": [False]}}):
            self.server.reply = 200, {**response, **invalid}
            with self.subTest(invalid=invalid), self.assertRaises(RuntimeError):
                self.client.search(body)

    def test_es_access_denied_distinct_from_timeout(self):
        for code in (401,403):
            self.server.reply = code, {"error":"secret"}
            with self.assertRaises(AccessDenied):
                self.client.search({"size":1})

    def test_no_redirect_or_error_leak(self):
        for status, payload in ((307, {}), (401, {"error": "secret"}), (200, b"secret"),
                                (200, {"choices": [{"message": {"content": "secret"},
                                                    "finish_reason": "length"}]})):
            self.server.calls.clear()
            self.server.reply = status, payload
            with self.subTest(status=status), self.assertRaises(RuntimeError) as exc:
                self.client.chat("secret", "secret")
            self.assertNotIn("secret", str(exc.exception))
            self.assertEqual(len(self.server.calls), 1)

    def test_invalid_config(self):
        for index in ("*", "a,b", "../foo", "bad?query", ""):
            self.cfg["index"] = index
            with self.assertRaises(RuntimeError):
                self.client.search({})
        for url in ("http://secret@localhost", "file:///etc/hosts", "localhost", "https://x:bad"):
            os.environ["GEMMA_CHAT_URL"] = url
            with self.assertRaises(RuntimeError) as exc:
                self.client.chat("", "")
            self.assertNotIn("secret", str(exc.exception))
        self.assertEqual(self.server.calls, [])

    def test_chat_and_embedding_permission(self):
        for code in (401,403):
            self.server.reply=code, {}
            with self.assertRaises(AccessDenied):
                self.client.chat("s","u")
            with self.assertRaises(AccessDenied):
                self.client.embed("x")
