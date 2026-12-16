"""저장된 생성 결과와 새 합성 문서에서 개념별 확장의 검색 범위를 확인한다."""
from copy import deepcopy
import json
import unittest

from gemma_es.demo import ACL, REF, example_config
from gemma_es.direct import DirectEngine
from gemma_es.engine import SearchEngine
from nl2dsl.experiment import DATA, PROXY, read
from tests.mini_index import MiniIndex


def q05(path):
    return next(row for row in read(path) if row["qid"] == "q05")


class ConceptReplayTests(unittest.TestCase):
    def test_existing_plans_joined_spelling_and_existing_or(self):
        query = q05(DATA / "questions.jsonl")["query"]
        probe = q05(DATA / "probes.jsonl")
        index = MiniIndex(read(DATA / "corpus.jsonl") + [probe["keep"], probe["drop"]])
        groups = [["서보 드라이브", "서보드라이브"], ["과전류", "OC"]]

        def ids(requests):
            hits = index.search(requests["bm25:1"])["hits"]["hits"]
            return {hit["_id"] for hit in hits}

        for arm in ("A", "AD", "B", "BD"):
            with self.subTest(arm=arm):
                engine = DirectEngine if arm.startswith("A") else SearchEngine
                plan = q05(PROXY / f"{arm}.jsonl")["output"]
                original = deepcopy(plan)
                opts = dict(plan=plan, mode="bm25", as_of=REF, user_filters=deepcopy(ACL))
                cfg = example_config()
                before = engine(cfg).preview(query, **opts)["requests"]
                after = engine(dict(cfg, concept_groups=groups)).preview(query, **opts)["requests"]
                self.assertEqual(plan, original)
                self.assertEqual(after["bm25:0"], before["bm25:0"])
                outer = after["bm25:1"]["query"]["bool"]
                self.assertEqual(outer["filter"][:len(ACL)], ACL)
                for term in ("과전류", "OC"):
                    self.assertEqual(json.dumps(outer, ensure_ascii=False).count(f'"{term}"'), 1)
                self.assertEqual(ids(before), {"214499", "903532"})
                # 붙임 표기로 둘 다 복구한다. OC 0건과 1건의 구분은 여전히 남는다.
                self.assertEqual(ids(after), {"214499", "903532", "p05", "n05"})

    def test_new_concepts_in_different_fields_with_preference_and_exclusion(self):
        cfg = dict(example_config(), concept_groups=[
            ["제어 밸브", "제어밸브"], ["누설", "LEAK"], ["모의", "연습"]])
        query = "제목은 제어 밸브, 본문은 누설 관련 기록. 모의 제외, 야간 우선"
        plan = {"query": {"bool": {
            "must": [{"match": {"title": {"query": "제어 밸브", "operator": "and"}}},
                     {"match": {"body": "누설"}}],
            "must_not": [{"match": {"body": "모의"}}],
            "should": [{"match": {"body": "야간"}}], "minimum_should_match": 0,
        }}}
        index = MiniIndex([
            dict(_id=name, tenant=tenant, title=title, body=body)
            for name, tenant, title, body in [
                ("day", "a", "제어밸브", "LEAK 연습"),
                ("night", "a", "제어밸브", "LEAK 야간"),
                ("excluded", "a", "제어밸브", "LEAK 모의"),
                ("partial", "a", "밸브", "LEAK"),
                ("wrong_field", "a", "제어밸브 LEAK", "점검"),
                ("private", "b", "제어밸브", "LEAK 야간"),
            ]
        ])
        output = DirectEngine(cfg, index).search(query, mode="bm25", plan=plan, user_filters=ACL)
        self.assertEqual([h["_id"] for h in output["hits"]], ["night", "day"])
