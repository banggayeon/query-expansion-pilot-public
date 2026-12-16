"""단일 BM25 저장 응답의 계약 시험. 생성기 구현 및 실서버 호출 없음."""
from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, Protocol
import unittest
from unittest.mock import Mock

from gemma_es.config import ROOT, validate_config
from gemma_es.demo import ACL, REF, Offline, example_config, examples
from gemma_es.dsl import access_filters, requests_for, resolve
from gemma_es.fusion import fuse
from gemma_es.planner import PlanError, check_query, parse_response, require, valid_text
from gemma_es.transport import AccessDenied
from pilot.evaluate import evaluate, load_gold
from run_pilot import allocate, docid


@dataclass(frozen=True)
class DirectInput:
    query: str
    as_of: date
    text_fields: tuple[str, ...]


class DirectGenerator(Protocol):
    def generate(self, request: DirectInput, chat: Callable[[str, str], str]) -> str:
        """ES query 절 하나를 JSON 문자열로 반환한다."""
        ...


def accept_direct(request: DirectInput, text: str) -> dict:
    """이 예제는 단일 match와 명시적 operator만 승인한다."""
    clause = parse_response(text)
    require(type(clause) is dict and set(clause) == {"match"}, "match 절 필요")
    fields = clause["match"]
    require(type(fields) is dict and len(fields) == 1, "필드 수 오류")
    (field, spec), = fields.items()
    require(field in request.text_fields, "필드 오류")
    require(type(spec) is dict and set(spec) == {"query", "operator"}, "옵션 오류")
    value, op = spec["query"], spec["operator"]
    require(valid_text(value, 180) and op in ("and", "or"), "검색어 또는 연산 오류")
    return dict(id="g1", need=request.query, scope=None, verify=[],
                rank={"match": {field: {"query": value, "operator": op}}})


def replay(cfg, case, saved: str, search: Callable[[dict], dict], *,
           direct: bool, user_filters: list, pool: int = 10, k: int = 3) -> dict:
    """성공 시 기존 평가 행 하나를 만든다. 실패는 상위 실행기로 전파한다."""
    validate_config(cfg)
    require(type(k) is int and type(pool) is int and 1 <= k <= pool <= cfg["window"], "예산")
    q = case["query"]
    check_query(q)
    if not cfg["require_user_filters"]:
        raise PermissionError("예제는 명시적 사용자 필터가 필요합니다.")
    acl = access_filters(cfg, user_filters)
    if direct:
        goal = accept_direct(DirectInput(q, REF, tuple(cfg["text_fields"])), saved)
    else:
        plan = parse_response(saved)
        goal, = resolve(dict(cfg, max_goals=1), q, plan, REF)
        require(not plan["unresolved"] and not goal["verify"], "단일 절 비교 범위 초과")

    bodies, _ = requests_for(cfg, acl, "bm25", 1, goal["need"], goal["scope"], goal["rank"])
    slots = allocate({"requests": bodies, "reused_routes": {}}, pool)
    route = "bm25:1"
    body = bodies[route]
    body["size"] = slots[route]
    response = search(body)
    if (not isinstance(response, dict) or response.get("timed_out") is not False
            or "_shards" not in response):
        raise RuntimeError("완전성 정보 누락")
    ranked = fuse(dict(cfg, top_k=pool), {route: response})
    n = len(response["hits"]["hits"])
    if n > pool:
        raise RuntimeError("슬롯 초과")
    ids = [docid(hit) for hit in ranked]
    return dict(qid=case["qid"], system="direct_replay" if direct else "ir_replay",
                candidates=ids, ranked=ids[:k], status="ok" if ids else "partial",
                requested_slots=pool, returned_slots=n, searches=1, llm_calls=0,
                embedding_calls=0, check_status="not_run")


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.cfg = example_config()
        self.case = dict(examples()["negation"], qid="negation")
        self.search = Mock(wraps=Offline(self.case).search)
        self.saved = '{"match":{"body":{"query":"온도 알람","operator":"and"}}}'

    def test_same_ranking_and_evaluation(self):
        # 동일한 의미의 두 고정 응답으로 연결만 확인한다.
        ir = dict(goals=[dict(need=self.case["query"], verify=[], scope={},
                              rank=dict(field="body", match="온도 알람", operator="and"))],
                  unresolved=[])
        rows = [replay(self.cfg, self.case, saved, self.search, direct=direct, user_filters=ACL)
                for direct, saved in [(True, self.saved), (False, json.dumps(ir))]]
        for call in self.search.call_args_list:
            body = call.args[0]
            self.assertEqual(body["query"]["bool"]["filter"], ACL)
            self.assertEqual(body["size"], 10)
        self.assertEqual(rows[0]["candidates"], rows[1]["candidates"])
        gold = load_gold(ROOT / "examples/pilot_gold.jsonl", 3)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "runs.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
            details = evaluate({"negation": gold["negation"]}, path, "ir_replay", 10, 3)
        self.assertEqual([(r["hit"], r["conflict"]) for r in details], [(1, 1), (1, 1)])

    def test_reject_before_search(self):
        for invalid in ['{"size":1}', '{"match":{},"match":{}}', '{"script":{}}',
                        self.saved.replace("body", "tenant"),
                        self.saved.replace('"and"', '"and","extra":1')]:
            with self.subTest(invalid=invalid), self.assertRaises(PlanError):
                replay(self.cfg, self.case, invalid, self.search, direct=True, user_filters=ACL)
        with self.assertRaises(PermissionError):
            replay(self.cfg, self.case, self.saved, self.search, direct=True, user_filters=[])
        with self.assertRaises(ValueError):
            replay(self.cfg, self.case, self.saved, self.search, direct=True, user_filters=ACL, pool=2)
        self.search.assert_not_called()

    def test_failures_propagate(self):
        for exc in [AccessDenied, PermissionError, TimeoutError]:
            with self.subTest(exc=exc), self.assertRaises(exc):
                replay(self.cfg, self.case, self.saved, Mock(side_effect=exc),
                       direct=True, user_filters=ACL)
        for bad in [{"hits": {"hits": []}}, {"timed_out": False, "_shards": {"failed": 1},
                                              "hits": {"hits": []}}]:
            with self.assertRaises(RuntimeError):
                replay(self.cfg, self.case, self.saved, Mock(return_value=bad),
                       direct=True, user_filters=ACL)


if __name__ == "__main__":
    unittest.main()
