"""H4 평가 전용. 한 질문의 같은 계획 응답을 세 검색 모드에 재생한다."""
import argparse
import hashlib
import json
from contextlib import ExitStack
from datetime import date
from pathlib import Path
from time import perf_counter

from gemma_es.config import load_config, validate_config
from gemma_es.dsl import access_filters, resolve
from gemma_es.planner import messages, parse_response
from gemma_es.transport import AccessDenied, Clients
from run_pilot import fixtures, read_input, run_arm

MODES = ("bm25", "dense", "hybrid")


def _sha(obj):
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ReplayMismatch(Exception):
    """원 실행기의 계획 오류 폴백으로 삼켜지면 안 되는 불일치."""


class _Replay:
    def __init__(self, client, prompt, response, error):
        self.client, self.prompt = client, prompt
        self.response, self.error = response, error
        self.replayed = 0

    def chat(self, *args):
        if args != self.prompt or self.replayed:
            raise ReplayMismatch("계획 프롬프트가 다르거나 두 번째 chat을 요청했습니다.")
        self.replayed += 1
        if self.error:
            raise self.error("계획 요청 실패")
        return self.response

    def embed(self, text):
        return self.client.embed(text)

    def search(self, body):
        return self.client.search(body)


def run_fixed(cfg, client, qid, query, ref, *, user_filters=None, offline=False, rotation=0):
    """단일 qid 비교. 권한 필터는 인증된 호출부에서만 받는다."""
    validate_config(cfg)
    acl = access_filters(cfg, user_filters)
    if cfg["window"] < 40:
        raise ValueError("40슬롯 비교에는 window >= 40이 필요합니다.")
    if client is None:
        if offline:
            raise ValueError("offline에는 모의 클라이언트가 필요합니다.")
        client = Clients(cfg)
    prompt = messages(cfg, query, ref)
    config_hash = _sha(cfg)
    context = _sha([config_hash, acl, prompt, ref.isoformat(), offline, 40, 10])
    start = perf_counter()
    response = error = failure = plan_hash = None
    try:
        response = client.chat(*prompt)
        plan = parse_response(response)
        resolve(cfg, query, plan, ref)
        plan_hash = _sha(plan)
    except (AccessDenied, PermissionError):
        raise
    except (ValueError, RuntimeError, OSError, RecursionError) as exc:
        failure = type(exc).__name__
        if response is None:
            # 요청 자체가 실패한 경우. 잘못된 응답 문자열은 원본으로 재생한다.
            error = RuntimeError
    elapsed = round(1000 * (perf_counter() - start), 2)
    rotation %= len(MODES)
    order = MODES[rotation:] + MODES[:rotation]
    common = dict(plan_sha256=plan_hash, config_sha256=config_hash, context_sha256=context,
                  as_of=ref.isoformat(), offline=offline)
    meta = dict(qid=qid, order=order, status="fallback_raw" if failure else "ok",
                llm_calls=1, latency_ms=elapsed, plan_failure=failure, **common)
    results = {}
    for mode in order:
        proxy = _Replay(client, prompt, response, error)
        rows, diag = run_arm(cfg, proxy, qid, query, ref, "planned", mode=mode, pool=40,
                             k=10, user_filters=user_filters, offline=offline)
        row, = rows
        if (proxy.replayed != 1 or row["llm_calls"] != 1
                or (row["status"] == "fallback_raw") != bool(failure)):
            raise ReplayMismatch("계획 재생 횟수 또는 폴백 상태 불일치")
        # run_arm의 계수에는 재생된 chat도 포함됨. 실제 계획 비용은 planning.jsonl 단 한 행.
        row["llm_calls"] = 0
        diag.update(common, plan_failure=failure, cost_scope="search_with_local_replay")
        results[mode] = row, diag
    return meta, results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--input", type=Path, help="실제 서버를 호출하는 사내 평가용 질문 파일")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--as-of", type=date.fromisoformat)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.demo:
        if args.config is not None or args.as_of is not None:
            parser.error("--demo는 고정 설정과 기준일만 사용합니다.")
        from gemma_es.demo import REF, ACL, example_config
        cfg, ref, acl, items = dict(example_config(), window=50), REF, ACL, list(fixtures())
    else:
        if not args.config or not args.as_of:
            parser.error("--input은 명시적 --config와 --as-of가 필요합니다.")
        cfg, ref, acl, items = load_config(args.config), args.as_of, None, list(read_input(args.input))
    access_filters(cfg, acl)
    args.out.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        def output(path):
            return stack.enter_context(path.open("x", encoding="utf-8"))

        def log(stream, record):
            print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=stream, flush=True)

        costs = output(args.out / "planning.jsonl")
        streams = {}
        for mode in MODES:
            path = args.out / mode
            path.mkdir()
            streams[mode] = [output(path / f) for f in ("runs.jsonl", "diagnostics.jsonl")]
        for n, (qid, query, client) in enumerate(items):
            meta, results = run_fixed(cfg, client, qid, query, ref, user_filters=acl,
                                      offline=args.demo, rotation=n)
            log(costs, meta)
            for mode in MODES:
                for stream, record in zip(streams[mode], results[mode], strict=True):
                    log(stream, record)
    with (args.out / "COMPLETE.json").open("x", encoding="utf-8") as stream:
        log(stream, dict(n=len(items), modes=MODES, offline=args.demo, as_of=ref.isoformat(),
                         config_sha256=_sha(cfg), pool_k=40, k=10))
    print(f"완료 {len(items)}질의 × 3모드. 계획 비용은 planning.jsonl에 별도 기록했습니다.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, ReplayMismatch) as exc:
        raise SystemExit(f"실행 중단. 미완성 폴더는 채점하지 마세요. {type(exc).__name__}") from None
