import contextlib
from datetime import date
import io
import json
from pathlib import Path
import tempfile
import unittest

# Also support the standalone test command documented in pilot/README.md.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gemma_es.demo import example_config, ACL
from gemma_es.fusion import fuse
from run_pilot import fixtures, run_arm
from pilot.evaluate import evaluate, load_gold
from pilot.fixed_plan import main as frozen
from pilot.fuse import combine
from pilot.paired import analyze, summary

EX=Path(__file__).resolve().parents[1]/"examples"


def write(p, lines):
    p.write_text("".join(json.dumps(r)+"\n" for r in lines),encoding="utf-8")


def read(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]


class TestPaired(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root=Path(td.name)
        self.gold=self.root/"gold.jsonl"
        self.runs=self.root/"runs.jsonl"
        self.trace=self.root/"diagnostics.jsonl"
        self.gold.write_bytes((EX/"pilot_gold.jsonl").read_bytes())
        for path in (self.runs,self.trace):
            path.write_bytes((EX/"replay"/path.name).read_bytes())

    def score(self, kind="H5"):
        return list(summary(analyze(self.gold,self.root,kind)))[0]

    def test_rank_and_denominator(self):
        raw=evaluate(load_gold(self.gold,10), self.runs, "raw",40,10)
        self.assertEqual([r["first_complete_rank"] for r in raw],[5,3,1,2,2,1,2,2,1])
        out=self.score()
        self.assertEqual([out[k] for k in ("n","n_common_full","n_audited_full","common_full_removed",
                                          "additional_llm_calls","n_can_change_set")],[3,2,0,1,4,0])
        gold=read(self.gold)
        for g in gold:
            g["judged"]=sorted({d for row in read(self.runs) if row["qid"]==g["qid"]
                                for d in row["ranked"][:3]})
        write(self.gold,gold)
        self.assertEqual(self.score()["audited_full_removed"],1)

    def test_paired_rejects_bad_data(self):
        rows=read(self.runs)
        for key,bad in (("candidates",rows[-1]["candidates"][::-1]),
                        ("ranked",[]),("llm_calls",15),("embedding_calls",0),
                        ("status","unfamiliar"),("searches",1),("requested_slots",39)):
            with self.subTest(key=key):
                write(self.runs,rows[:-1]+[dict(rows[-1],**{key:bad})])
                with self.assertRaises(ValueError):
                    self.score()
        write(self.runs,[r for r in rows if r["system"]!="planned_checked"])
        with self.assertRaises(ValueError):
            self.score()

    def test_h3_controlled_offline(self):
        cfg=dict(example_config(),window=50)
        runs=[];traces=[]
        for q,query,client in fixtures():
            for arm in ("single","planned"):
                result,diag=run_arm(cfg,client,q,query,date(2026,12,15),arm,
                                   user_filters=ACL,offline=True)
                runs.extend(result);traces.append(diag)
        write(self.runs,runs);write(self.trace,traces)
        # The two-goal mock violates max_goals=1. The policy retains this fallback.
        self.assertEqual(self.score("H3")["left_fallback_raw"],1)
        traces[-1]["as_of"]="2023-01-01"
        write(self.trace,traces)
        with self.assertRaises(ValueError):
            self.score("H3")

    def test_h4_frozen_and_tamper(self):
        dest=self.root/"fixed"
        with contextlib.redirect_stdout(io.StringIO()):
            frozen(["--demo","--out",str(dest)])
        scores=analyze(self.gold,dest,"H4")
        result=next(summary(scores))
        self.assertEqual((result["n_plan_ok"],result["wins"],result["common_plan_calls"]),(3,1,3))
        p=dest/"hybrid"/"diagnostics.jsonl"
        logs=read(p)
        logs[0]["plan_sha256"]="0"*64
        write(p,logs)
        with self.assertRaisesRegex(ValueError,"plan_sha256"):
            analyze(self.gold,dest,"H4")

    def test_h1_unjudged_and_short_common(self):
        write(self.gold,[dict(qid="one",group="x",sets=[["a"]],conflicts=["b"])])
        rows=[dict(qid="one",system=arm,candidates=docs,ranked=docs,
                   searches=1,embedding_calls=0,llm_calls=0,latency_ms=1,
                   requested_slots=40,returned_slots=len(docs))
              for arm,docs in (("current",["b","c","d"]),("direct",["a"]))]
        write(self.runs,rows)
        out=self.score("H1")
        self.assertEqual((out["mean_delta_lo"],out["mean_delta_hi"],out["n_common_full"]),(0,1,0))
        gold=read(self.gold)
        gold[0]["judged"]=["a","b","c","d"]
        write(self.gold,gold)
        self.assertEqual(self.score("H1")["mean_delta_lo"],1)

    def test_rrf_tie_matches_engine(self):
        left,right=[["idx/Z",1]],[["idx/A",1]]
        def res(name):
            return {"hits":{"hits":[{"_index":"idx","_id":name,"_source":{}}]}}
        ref=fuse(example_config(),{"bm25:0":res("Z"),"dense:0":res("A")})
        self.assertEqual(combine(left,right)[4]["ranked"],["idx/"+r["_id"] for r in ref])
        self.assertEqual(combine(left,right,legacy_rrf_ties=True)[4]["ranked"][0],"idx/Z")
