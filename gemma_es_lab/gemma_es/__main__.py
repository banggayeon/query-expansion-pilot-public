import argparse
import json
import sys
from datetime import date
from pathlib import Path

from .config import load_config
from .demo import demo
from .engine import SearchEngine
from .mapping import check_mapping
from .planner import messages, parse_response, today


def main():
    cli = argparse.ArgumentParser(description="한국어 질의 → Gemma 계획 → ES 후보 검색")
    cli.add_argument("command", choices=["demo", "prompt", "check", "plan", "preview", "search"])
    cli.add_argument("--config", default="config.json")
    cli.add_argument("--query", "-q", help="생략하거나 - 를 넣으면 표준 입력 한 줄을 읽습니다.")
    cli.add_argument("--as-of", type=date.fromisoformat, help="상대 날짜 기준 YYYY-MM-DD, 기본 오늘 KST")
    cli.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    cli.add_argument("--debug", action="store_true", help="실제 벡터 대신 자리 표시자를 쓴 DSL 표시")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--raw", action="store_true", help="Gemma 없이 원문 질의만 사용")
    group.add_argument("--plan-file", help="plan 출력 JSON을 재검증해서 사용")
    args = cli.parse_args()
    if args.plan_file and args.command not in ("preview", "search"):
        cli.error("--plan-file은 preview, search에서만 지원합니다.")
    if args.raw and args.command not in ("demo", "preview", "search"):
        cli.error("--raw는 demo, preview, search에서만 지원합니다.")
    if args.command == "demo":
        return demo(args.mode, args.debug, args.raw)

    cfg = load_config(args.config)
    engine = SearchEngine(cfg)
    if args.command == "check":
        mapping = engine.clients.mapping()
        errors = check_mapping(cfg, mapping, dense=args.mode != "bm25")
        if errors:
            raise ValueError("매핑 오류\n" + "\n".join(errors))
        return {"mapping_ok": True, "indices": list(mapping), "checked_vector": args.mode != "bm25"}

    query = (input() if args.query in (None, "-") else args.query).strip()
    ref = args.as_of or today()
    if args.command == "prompt":
        system, user = messages(cfg, query, ref)
        return {"system": system, "user": json.loads(user)}
    if args.command == "plan":
        return engine.plan(query, as_of=ref)
    plan = None
    if args.plan_file:
        plan = parse_response(Path(args.plan_file).read_text(encoding="utf-8-sig"))
        if not isinstance(plan, dict):
            raise ValueError("저장된 계획은 JSON 객체여야 합니다.")
    opts = dict(mode=args.mode, as_of=ref, raw=args.raw, plan=plan)
    if args.command == "preview":
        return engine.preview(query, **opts)
    return engine.search(query, debug=args.debug, **opts)


if __name__ == "__main__":
    try:
        print(json.dumps(main(), ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, EOFError, ValueError, RuntimeError) as exc:
        print(f"실행 중단 | {exc}", file=sys.stderr)
        sys.exit(2)
