"""실서버 연결 없이 요청 경계와 비교 집계를 검사한다."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests.mini_index import MiniIndex
from .elastic import Local
from .replay_factorial import main


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name) / "results"
        self.args = ["--es-port", "19000", "--out", str(self.out)]
        self.created, self.deleted = [], []
        self.scenario = "same"
        self.analyzer = "standard"
        self.searches = 0

    def serve(self, method, path, data=None):
        if path == "/":
            return {"version": {"number": "8.15.5"}}
        self.assertRegex(path, r"^/qa-dsl-[a-f0-9]{32}(/|$)")
        name = path.split("/")[1]
        if method == "PUT" and path == "/" + name:
            self.assertNotIn(name, self.created)
            self.mapping = {name: {"mappings": data["mappings"]}}
            self.assertEqual(data["mappings"]["properties"]["title"]["analyzer"], self.analyzer)
            self.docs = []
            self.created.append(name)
            return {}
        self.assertEqual(name, self.created[-1])
        if method == "DELETE":
            self.assertEqual(path, "/" + name)
            self.deleted.append(name)
            return {}
        if path.endswith("/_mapping"):
            return self.mapping
        if method == "PUT" and "/_doc/" in path:
            self.docs.append(dict(data, _id=path.split("/")[-1]))
            return {}
        if path.endswith("/_refresh"):
            return {}
        self.assertEqual((method, path), ("POST", "/" + name + "/_search"))
        self.searches += 1
        reply = MiniIndex(self.docs).search(data)
        hits = reply["hits"]["hits"]
        for hit in hits:
            hit["_index"] = name
        if self.scenario == "reverse":
            hits.reverse()
        if self.scenario in ("U", "W"):
            hits[0]["_id"] = self.scenario
        return reply

    def test_same(self):
        with patch.object(Local, "request", side_effect=self.serve), patch("builtins.print"):
            main(self.args)
        self.assertEqual(len(self.created), 8)
        self.assertEqual(self.deleted, self.created)
        self.assertEqual(self.searches, 72)
        with (self.out / "results.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 48)
        for row in rows:
            self.assertEqual(row["ranked"], row["mini_ranked"])
            self.assertEqual(row["delta_hit"], "0")

    def test_analyzer_and_differences(self):
        self.scenario, self.analyzer = "reverse", "nori"
        with patch.object(Local, "request", side_effect=self.serve), patch("builtins.print"):
            main(self.args + ["--nori"])
        with (self.out / "results.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertTrue(any(row["ranked_changed"] == "1" for row in rows))
        self.assertTrue(any(row["delta_hit"] != "0" for row in rows))
        self.assertTrue(all(row["pool_set_changed"] == "0" for row in rows))

    def test_reject_leak_and_cleanup(self):
        for key in ("U", "W"):
            self.scenario = key
            with patch.object(Local, "request", side_effect=self.serve), patch("builtins.print"):
                with self.assertRaisesRegex(RuntimeError, "권한 또는 설비"):
                    main(self.args)
            self.assertEqual(self.deleted, self.created)
            self.assertFalse(self.out.exists())
