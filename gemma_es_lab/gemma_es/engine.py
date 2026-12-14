"""기존 서비스에서는 Clients 대신 같은 메서드가 있는 어댑터를 주입할 수 있다."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from .config import validate_config
from .dsl import access_filters, compile_plan, fill_vector
from .fusion import fuse
from .planner import messages, parse_response, today, validate_plan
from .transport import Clients


class SearchEngine:
    def __init__(self, cfg, clients=None):
        validate_config(cfg)
        self.cfg = deepcopy(cfg)
        self.clients = clients if clients is not None else Clients(self.cfg)

    def plan(self, query, *, as_of=None):
        ref = as_of or today()
        system, user = messages(self.cfg, query, ref)
        response = self.clients.chat(system, user)
        return validate_plan(parse_response(response), self.cfg, query, ref)

    def preview(self, query, *, as_of=None, mode="hybrid", user_filters=None,
                plan=None, raw=False):
        """요청 미리 보기. 실제 임베딩과 ES 호출은 하지 않는다."""
        ref = as_of or today()
        if raw and plan is not None:
            raise ValueError("원문 검색에는 저장된 계획을 지정할 수 없습니다.")
        access_filters(self.cfg, user_filters)  # 필수 접근 제약 누락 시 모델 호출 전 차단
        if not raw and plan is None:
            plan = self.plan(query, as_of=ref)
        result = compile_plan(self.cfg, query, plan, ref, user_filters=user_filters, mode=mode)
        return {"as_of": ref.isoformat(), "mode": mode, "raw": raw, "plan": plan, **result}

    def search(self, query, *, debug=False, **kwargs):
        trace = self.preview(query, **kwargs)

        def run(route):
            body = deepcopy(trace["requests"][route])
            if route in trace["embedding_inputs"]:
                vector = self.clients.embed(trace["embedding_inputs"][route])
                fill_vector(body, vector, self.cfg["vector_dims"])
            return self.clients.search(body)

        # 분기마다 독립 요청. 하나라도 실패하면 오류를 전달해 누락을 감추지 않는다.
        with ThreadPoolExecutor(max_workers=len(trace["requests"])) as pool:
            tasks = {r: pool.submit(run, r) for r in trace["requests"]}
            responses = {r: task.result() for r, task in tasks.items()}
        hits = fuse(self.cfg, responses)
        if not debug:
            trace.pop("requests")
            trace.pop("embedding_inputs")
        return {"candidate_only": True, **trace,
                "route_counts": {r: len(v["hits"]["hits"]) for r, v in responses.items()},
                "hits": hits}
