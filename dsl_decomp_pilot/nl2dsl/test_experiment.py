"""고정 응답 재생 및 네트워크 없는 실제 요청 경로 검사."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from . import experiment as e
from .probes import mini_pair, replay_probes


class Trial(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        silence = redirect_stdout(io.StringIO())
        silence.__enter__()
        self.addCleanup(silence.__exit__, None, None, None)
        self.base = Path(tmp.name)
        self.folder = self.base/"responses"
        self.search = e.MiniIndex(e.read(e.DATA/"corpus.jsonl")).search
        self.qs, self.saved, _ = e.inputs(e.PROXY)

    def test_proxy(self):
        calls = Mock(side_effect=self.search)
        rows = e.replay(self.base/"first", calls, "unit")
        self.assertEqual(60, calls.call_count)
        for args, _ in calls.call_args_list:
            self.assertEqual(args[0]["size"], 10)
            self.assertNotIn("knn", args[0])
            self.assertIn("tenant", e.dump(args[0]))
        def total(key):
            return [sum(r[key] for r in rows if r["arm"]==a) for a in (*e.ARMS,"soft")]
        self.assertEqual(total("hit"), [6,10,10,10,10,10])
        self.assertEqual(total("hit_low"), [4,10,10,10,10,10])
        self.assertEqual(total("hit_high"), [8,10,10,10,10,10])
        self.assertEqual(total("conflict"), [10,0,0,0,0,6])
        self.assertEqual(total("unresolved"), [0,0,2,0,2,0])
        self.assertEqual(total("pool_hit"), [10]*6)
        with self.assertRaises(ValueError):
            e.replay(self.base/"first", calls, "unit")

    def test_probes(self):
        rows = replay_probes(self.base/"pair", mini_pair, "unit")
        self.assertEqual(len(rows),60)
        for a, count in zip((*e.ARMS,"soft"), [0,1,1,1,1,4], strict=True):
            self.assertEqual(sum(r["passed"] for r in rows if r["arm"]==a), count)

    def test_target(self):
        client = e.TrialChat(e.example_config())
        sequence = list(e.STAGES)
        def fake(name, payload):
            self.assertEqual(name, "chat")
            stage = sequence.pop(0)
            data = json.loads(payload["messages"][1]["content"])
            self.assertEqual(data["query"], self.qs[0]["query"])
            self.assertFalse(set(data).intersection({"gold","sets","docs","criteria","conflicts","qid"}))
            self.assertEqual("decomposition" in data, stage in {"AD","BD"})
            if stage in {"AD","BD"}:
                self.assertEqual(data["decomposition"], json.loads(self.saved["q01","D"]))
            if stage in {"B","BD"}:
                self.assertEqual(data["max_goals"], 1)
            return dict(choices=[dict(finish_reason="stop",message=dict(content=self.saved["q01",stage]))],
                        usage=dict(total_tokens=42))
        with patch.object(client, "_model_request", side_effect=fake):
            e.generate(self.folder, client.sample, "test", 1)
        self.assertFalse(sequence)
        self.assertEqual([r["usage"]["total_tokens"] for r in e.read(self.folder/"calls.jsonl")],[42]*5)
        rows = e.replay(self.base/"main", self.search, "unit", self.folder)
        self.assertEqual([r["hit"] for r in rows], [0,1,1,1,1])
        self.assertEqual(len(replay_probes(self.base/"pair",mini_pair,"unit",self.folder)),5)
        (self.folder/"A.jsonl").write_text("{}",encoding="utf-8")
        with self.assertRaises(ValueError):
            e.inputs(self.folder)

    def test_invalid(self):
        chat = Mock(side_effect=[("bad", "stop", {}), (self.saved["q01","A"], "length", {}),
                                ("{}", "stop", {})])
        e.generate(self.folder, chat, "test",1)
        self.assertEqual(chat.call_count,3)
        calls = Mock(side_effect=self.search)
        rows = e.replay(self.base/"bad", calls, "unit", self.folder)
        self.assertEqual(calls.call_count,1)
        self.assertEqual([r["status"] for r in rows],
                         ["ok","rejected","rejected","invalid_D","invalid_D"])
        probes = replay_probes(self.base/"bad2",mini_pair,"unit",self.folder)
        self.assertEqual([r["status"] for r in probes], [r["status"] for r in rows])

    def test_server_errors_abort(self):
        with self.assertRaises(ConnectionError):
            e.generate(self.folder,Mock(side_effect=ConnectionError), "test",1)
        self.assertFalse((self.folder/"COMPLETE.json").exists())
        with self.assertRaises(RuntimeError):
            e.replay(self.base/"out", Mock(side_effect=RuntimeError),"unit")
        self.assertFalse((self.base/"out").exists())

    def test_pending_is_reported(self):
        obj = json.loads(self.saved["q01","B"])
        obj["goals"][0]["verify"] = ["과열이 실제로 발생했나"]
        _, flag = e.compile_one(self.qs[0]["query"], "B", e.dump(obj))
        self.assertTrue(flag)

    def test_only_one_goal(self):
        bad = json.loads(self.saved["q01","B"])
        bad["goals"] *= 2
        with self.assertRaises(ValueError):
            e.compile_one(self.qs[0]["query"], "B", e.dump(bad))
