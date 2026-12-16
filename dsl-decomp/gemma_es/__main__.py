import argparse
import json
import sys
from datetime import date
from pathlib import Path

from .config import load_concepts, load_config
from .engine import SearchEngine
from .direct import DirectEngine
from .mapping import check_mapping
from .planner import parse_response, today


def mapping_status(engine, mode):
    mapping = engine.clients.mapping()
    errors = check_mapping(engine.cfg, mapping, dense=mode != "bm25")
    if errors:
        raise ValueError("매핑 오류\n" + "\n".join(errors))
    return {"mapping_ok": True, "index_count": len(mapping), "checked_vector": mode != "bm25"}


def run(args):
    if args.command == "demo":
        from .demo import demo
        return demo(args.case, args.mode, args.debug, args.raw)
    cfg = load_config(args.config)
    if args.concepts:
        cfg["concept_groups"] = load_concepts(args.concepts)
    if args.single:
        cfg["max_goals"] = 1
    engine = (DirectEngine if args.direct else SearchEngine)(cfg)
    if args.command == "trial":
        from .demo import trial
        return trial(engine.clients, args.debug)
    if args.command == "check":
        return mapping_status(engine, args.mode)
    query = (input() if args.query in (None, "-") else args.query).strip()
    ref = args.as_of or today()
    if args.command == "prompt":
        system, user = engine._messages(cfg, query, ref)
        return {"system": system, "user": json.loads(user)}
    if args.command == "plan":
        return engine.plan(query, as_of=ref)
    plan = None
    if args.plan_file:
        plan = parse_response(Path(args.plan_file).read_text(encoding="utf-8-sig"))
        if not isinstance(plan, dict):
            raise ValueError("저장된 계획은 JSON 객체여야 합니다.")
    options = dict(mode=args.mode, as_of=ref, raw=args.raw, plan=plan)
    if args.command == "preview":
        return engine.preview(query, **options)
    if args.command == "probe":
        summary = mapping_status(engine, args.mode)
        result = engine.search(query, **options)
        summary.update({k: result[k] for k in ("status", "issues", "durations_ms", "route_counts")})
        summary["connections_ok"] = not result["issues"]
        summary["candidates"] = len(result["hits"])
        return summary
    result = engine.search(query, debug=args.debug, **options)
    if args.verify:
        from .verify import verify_candidates
        checked = verify_candidates(result, query, engine.clients.chat, text_fields=cfg["text_fields"])
        result["checked_hits"] = checked["ranked"]
        result["check"] = {k: checked[k] for k in ("decisions", "calls", "issues")}
        if checked["issues"]:
            result["issues"]["check"] = "incomplete"
            result["verification"] = "incomplete"
        elif checked["decisions"]:
            result["verification"] = "reviewed"
    return result


def main():
    cli = argparse.ArgumentParser(description="한국어 검색 • Gemma 4 + Elasticsearch 8.15")
    cli.add_argument("command", choices=["demo", "trial", "prompt", "plan", "preview", "check", "probe", "search"])
    cli.add_argument("--config", default="config.json")
    cli.add_argument("--concepts", type=Path, help="개념별 표기 그룹 JSON 파일. 설정의 concept_groups를 대체")
    cli.add_argument("-q", "--query", help="생략하면 표준 입력 한 줄을 읽습니다.")
    cli.add_argument("--mode", choices=["hybrid", "bm25", "dense"], default="hybrid")
    cli.add_argument("--as-of", type=date.fromisoformat, help="YYYY-MM-DD, 기본은 한국 시간 오늘")
    cli.add_argument("--verify", action="store_true", help="search 후보의 허용 텍스트를 설정된 모델에 전송해 조건 판정, 최대 2회")
    cli.add_argument("--debug", action="store_true", help="search, trial 및 demo에서 계획과 요청 본문 포함")
    cli.add_argument("--case", choices=["constraints", "compare", "negation"], default="constraints")
    cli.add_argument("--out", type=Path, help="표준 출력 대신 새 UTF-8 JSON 파일에 저장")
    cli.add_argument("--direct", action="store_true", help="Gemma의 단일 네이티브 ES query를 검증 후 사용")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--single", action="store_true", help="분해 없이 단일 목표만 허용")
    group.add_argument("--raw", action="store_true", help="Gemma 없이 원문 검색")
    group.add_argument("--plan-file", help="Gemma 호출 대신 이전 plan 결과를 검증 후 실행")
    args = cli.parse_args()
    if args.concepts and (args.command not in ("preview", "probe", "search") or args.raw or args.mode == "dense"):
        cli.error("--concepts는 preview, probe, search의 생성된 bm25/hybrid 요청에만 적용합니다.")
    if args.direct and (args.command not in ("prompt","plan","preview","search","probe")
                        or args.single or args.raw or args.verify or args.mode == "dense"):
        cli.error("--direct는 prompt, plan, preview, search, probe의 bm25/hybrid 전용입니다. --single, --raw, --verify와 함께 쓸 수 없습니다.")
    if args.verify and (args.command != "search" or args.raw):
        cli.error("--verify는 원문 전용이 아닌 search에서만 사용합니다.")
    if args.raw and args.command not in ("demo", "search", "preview"):
        cli.error("--raw는 demo, search, preview에만 사용합니다.")
    if args.plan_file and args.command not in ("preview", "search"):
        cli.error("--plan-file은 preview와 search에만 사용합니다.")
    if args.single and args.command not in ("prompt", "plan", "preview", "search", "probe"):
        cli.error("--single을 적용할 수 없는 명령입니다.")
    if args.out and args.out.exists():
        cli.error("--out은 기존 파일을 덮어쓰지 않습니다.")
    data = run(args)
    rendered = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(rendered + "\n")
    else:
        print(rendered)
    return 3 if data.get("issues") else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, OSError, EOFError) as exc:
        print(f"실행 중단 | {exc}", file=sys.stderr)
        sys.exit(2)
