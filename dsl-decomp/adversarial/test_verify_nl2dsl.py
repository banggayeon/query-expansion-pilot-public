"""네트워크 없이 E01의 로컬 ES 경계와 공통 평가 연결을 검사한다."""
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from nl2dsl.experiment import DATA, read
from tests.mini_index import MiniIndex
from .elastic import Local
from .verify_nl2dsl import main


class VerifyTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "scores"
        self.args = ["--es-port", "19215", "--out", str(self.out)]
        self.root = dict(cluster_name="v3-synthetic-only", version={"number": "8.15.5"})
        self.created, self.deleted = [], []
        self.failure = None
        self.analyzer = "standard"
        self.pairs = []

    def serve(self, verb, path, data=None):
        if (verb, path) == ("GET", "/"):
            return self.root
        self.assertRegex(path, r"^/qa-nl2dsl-[0-9a-f]{32}(/|$)")
        name = path.split("/")[1]
        if verb == "PUT" and path == "/" + name:
            if self.failure == "collision":
                raise RuntimeError({"status": 400})
            self.created.append(name)
            self.docs, self.bodies = [], []
            props = data["mappings"]["properties"]
            for field in ("title", "body"):
                self.assertEqual(props[field], dict(type="text", analyzer=self.analyzer))
            self.assertEqual(props["written_at"]["type"], "date")
            return dict(index=name, acknowledged=True)
        self.assertEqual(name, self.created[-1])
        if verb == "DELETE":
            self.assertEqual(path, "/" + name)
            self.deleted.append(name)
            return dict(acknowledged=True)
        if verb == "PUT" and "/_create/" in path:
            self.assertNotIn("_id", data)
            self.docs.append(dict(data, _id=path.split("/")[-1]))
            return {}
        if path.endswith("/_refresh"):
            expected = self.pairs[len(self.created)-1] if self.pairs else read(DATA / "corpus.jsonl")
            self.assertEqual(self.docs, expected)
            return {"_shards": {"failed": int(self.failure == "refresh")}}
        self.assertEqual((verb, path), ("POST", "/" + name + "/_search"))
        self.bodies.append(data)
        result = MiniIndex(self.docs).search(data)
        for hit in result["hits"]["hits"]:
            hit["_index"] = name
        if len(self.bodies) == 2:  # 첫 생성군 검색에만 오류를 주입한다.
            if isinstance(self.failure, Exception):
                raise self.failure
            if self.failure == "index":
                result["hits"]["hits"][0]["_index"] = "demo"
            if self.failure == "timeout":
                result["timed_out"] = True
        return result

    def run_cli(self, *extra):
        with patch.object(Local, "request", side_effect=self.serve), redirect_stdout(StringIO()):
            main(self.args + list(extra))

    def test_common_replay(self):
        self.run_cli()
        self.assertEqual(len(self.created), 1)
        self.assertEqual(self.deleted, self.created)
        trace = read(self.out / "trace.jsonl")
        self.assertEqual(len(trace), 60)
        self.assertEqual(self.bodies, [r["body"] for r in trace])
        self.assertTrue(trace[0]["candidates"])
        self.assertTrue(all(i.startswith("demo/") for r in trace for i in r["candidates"]))
        meta = json.loads((self.out / "COMPLETE.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["backend"], "es-8.15.5-standard")

    def test_nori_and_responses(self):
        self.analyzer = "nori"
        with patch("adversarial.verify_nl2dsl.replay") as replay:
            self.run_cli("--nori", "--responses", str(self.out.parent))
        self.assertEqual(replay.call_args.args[2], "es-8.15.5-nori")
        self.assertEqual(replay.call_args.kwargs["responses"], self.out.parent)
        self.assertEqual(self.deleted, self.created)

    def test_isolated_probes_and_search_400(self):
        self.pairs = [[r["keep"], r["drop"]] for r in read(DATA / "probes.jsonl")]
        self.failure = RuntimeError({"status": 400, "error": "rejected"})
        self.run_cli("--probes")
        self.assertEqual(len(set(self.created)), 10)
        self.assertEqual(self.deleted, self.created)
        with (self.out / "probes.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 60)
        for row in rows:
            self.assertEqual(row["status"], "query_error" if row["arm"] == "A" else "ok")
            if row["arm"] == "A":
                self.assertEqual(row["empty"], "0")

    def test_no_writes_to_other_cluster_or_delete_after_create_failure(self):
        for cluster, version in [("other", "8.15.5"), ("v3-synthetic-only", "8.15.4")]:
            self.root.update(cluster_name=cluster, version=dict(number=version))
            with self.assertRaises(RuntimeError):
                self.run_cli()
        self.root["version"]["number"] = "8.15.5"
        self.failure = "collision"
        with self.assertRaises(RuntimeError):
            self.run_cli()
        self.assertEqual(self.created, [])
        self.assertEqual(self.deleted, [])

    def test_search_400_counts_once(self):
        self.failure = RuntimeError({"status": 400, "error": "rejected"})
        self.run_cli()
        trace = read(self.out / "trace.jsonl")
        self.assertEqual(len(self.bodies), 60)
        self.assertEqual([r["status"] for r in trace if r["status"] != "ok"], ["query_error"])
        self.assertEqual(self.deleted, self.created)

    def test_abort_and_cleanup(self):
        for err in ("refresh", "index", "timeout", RuntimeError({"status": 503}),
                    ValueError("invalid JSON"), ConnectionError()):
            self.failure = err
            with self.subTest(error=err), self.assertRaises((RuntimeError, ConnectionError)):
                self.run_cli()
            self.assertEqual(self.deleted, self.created)
            self.assertFalse(self.out.exists())
