"""고정 응답으로 호출 경로만 확인한다. 검색 품질 수치가 아니다."""
import json
from datetime import date
from .config import ROOT, load_config
from .engine import SearchEngine


def examples():
    return json.loads((ROOT / "examples/cases.json").read_text(encoding="utf-8"))


class DemoClients:
    def __init__(self, case):
        self.case = case

    def chat(self, system, user):
        assert json.loads(user)["query"] == self.case["query"]
        return json.dumps(self.case["plan"], ensure_ascii=False)

    def embed(self, text):
        return [1.0, 0.0, 0.1] if text == self.case["query"] else [0.0, 1.0, 0.1]

    def search(self, body):
        notes = {
            "A": "온도 알람 발생. 리셋 후에도 재발해 커넥터를 재체결하고 정상 복귀.",
            "B": "온도 알람 발생. 리셋으로 복구. 추가 조치는 없었음.",
            "C": "온도 경보 확인. 아직 조치 결과 기록 없음."
        }
        ids = ("BA" if "knn" not in body else
               "AC" if body["knn"]["query_vector"][0] else "ACB")
        return {"timed_out": False, "_shards": {"failed": 0},
                "hits": {"hits": [
                    {"_index": "demo", "_id": k, "_source": {
                        "equipment_id": "EQ-17", "written_at": "2026-11-16",
                        "title": "합성 예시 " + k, "body": notes[k]}} for k in ids]}}


def demo(mode="hybrid", debug=False, raw=False):
    cfg = load_config(ROOT / "config.example.json")
    cfg["vector_dims"] = 3
    case = examples()[0]
    result = SearchEngine(cfg, DemoClients(case)).search(
        case["query"], mode=mode, debug=debug, raw=raw, as_of=date(2026, 12, 14))
    return {"demo": "가상 문서와 미리 정한 순위. 실제 모델 또는 ES 성능이 아닙니다.",
            "query": case["query"], **result}
