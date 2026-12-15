"""이미 실행한 어휘 검색 DSL의 조건 보존 여부를 사람이 검토한다."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import secrets

from .evaluate import records, require, save_csv, valid_id
from .run_contract import digest, validate

KINDS = ("required", "preferred", "excluded")
RATINGS = ("preserved", "missing", "stronger", "weaker", "wrong", "unknown")
COLUMNS = ("task", "condition", "rating", "reason")


def load_conditions(path, manifest):
    data = {}
    for row, loc in records(path):
        qid, items = row.get("qid"), row.get("conditions")
        require(valid_id(qid) and qid not in data, f"{loc} 고유 qid 필요")
        require(isinstance(row.get("query"), str) and isinstance(items, list) and items,
                f"{loc} 원문과 조건 목록 필요")
        seen = set()
        for item in items:
            require(isinstance(item, dict) and set(item) == {"kind", "scope", "text", "probe"}
                    and item["kind"] in KINDS and all(map(valid_id, item.values())),
                    f"{loc} kind, scope, text, probe 확인")
            key = (item["scope"], item["text"])
            require(key not in seen, f"{loc} 같은 목적 안에서 조건 중복")
            seen.add(key)
        data[qid] = row
    require(set(data) == set(manifest["qids"]), "실행 질문과 조건표의 qid 불일치")
    inputs = [[q, data[q]["query"]] for q in manifest["qids"]]
    require(digest(inputs) == manifest["questions_sha256"], "실행과 다른 질문 원문")
    return data


def write_lines(path, rows):
    with path.open("x", encoding="utf-8") as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False, sort_keys=True), file=f)


def readable(sheets):
    for s in sheets:
        yield f"{s['task']}   기준일 {s['as_of']}\n{s['query']}\n"
        for c in s["conditions"]:
            yield f"{c['condition']}  [{c['kind']}] {c['scope']}  {c['text']}\n    {c['probe']}"
        yield json.dumps(s["clauses"], ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def prepare(conditions, diagnostics, out):
    mode = diagnostics.parent.name
    manifest = validate(diagnostics.parent.parent)
    require(diagnostics.name == "diagnostics.jsonl" and mode in manifest["modes"],
            "실행 폴더 내 한 모드의 diagnostics.jsonl을 지정하세요.")
    data = load_conditions(conditions, manifest)
    tasks, links = {}, []
    for d, loc in records(diagnostics):
        q = d["qid"]
        task = None
        # 생성 실패도 분모에 남기되 존재하지 않는 DSL을 사람이 추측하지 않는다.
        if not d["plan_failure"]:
            review = d.get("review")
            dsl = review.get("dsl") if isinstance(review, dict) else None
            require(isinstance(dsl, dict) and dsl and all(
                isinstance(v, dict) and isinstance(v.get("query"), dict) and v["query"]
                for v in dsl.values()), f"{loc} 검수용 DSL 없음. --audit-plans 실행분 필요")
            clauses = [v["query"] for v in dsl.values()]
            key = digest([q, clauses])
            if key not in tasks:
                items = [dict(condition=f"C{i}", **c)
                         for i, c in enumerate(data[q]["conditions"], 1)]
                tasks[key] = dict(task="T"+secrets.token_hex(8), query=data[q]["query"],
                                  as_of=manifest["as_of"], clauses=clauses, conditions=items)
            task = tasks[key]["task"]
        for i, c in enumerate(data[q]["conditions"], 1):
            links.append(dict(task=task, condition=f"C{i}", kind=c["kind"], qid=q,
                              system=d["system"], partial=d["status"] == "partial",
                              request_issues=bool(d["issues"])))
    sheets = list(tasks.values())
    secrets.SystemRandom().shuffle(sheets)
    ratings = [dict(task=s["task"], condition=c["condition"], rating="", reason="")
               for s in sheets for c in s["conditions"]]
    private = dict(mode=mode, offline=manifest["offline"], conditions=digest(data),
                   worksheet=digest(sheets), links=links)
    out.mkdir(parents=True, exist_ok=False)
    write_lines(out/"worksheet.jsonl", sheets)
    (out/"worksheet.txt").write_text("\n".join(readable(sheets)), encoding="utf-8")
    save_csv(out/"ratings.csv", ratings)
    (out/"private.json").write_text(json.dumps(private, ensure_ascii=False), encoding="utf-8")
    print(f"검토할 조건 {len(ratings)}건. private.json은 검토자에게 제공하지 마세요.")


def score(folder, out):
    info = json.loads((folder/"private.json").read_text(encoding="utf-8"))
    sheets = [s for s, _ in records(folder/"worksheet.jsonl")]
    require(digest(sheets) == info["worksheet"] and "\n".join(readable(sheets)) ==
            (folder/"worksheet.txt").read_text(encoding="utf-8"), "검토용 질문 또는 DSL이 변경됨")
    links = info["links"]
    needed = {(r["task"], r["condition"]) for r in links if r["task"]}
    ratings = {}
    with (folder/"ratings.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        require(tuple(reader.fieldnames or ()) == COLUMNS, "ratings.csv 열 확인")
        for r in reader:
            key = (r["task"], r["condition"])
            require(key in needed and key not in ratings and None not in r,
                    f"{reader.line_num}행 검토 번호 누락, 중복 또는 형식 오류")
            require(r["rating"] in RATINGS and (r["reason"] or "").strip(),
                    f"{reader.line_num}행 판정과 근거 필요")
            ratings[key] = r["rating"], r["reason"]
    require(set(ratings) == needed, "조건별 판정 누락")
    groups = defaultdict(list)
    for row in links:
        key = (row["task"], row["condition"])
        row["rating"], row["reason"] = ratings[key] if row["task"] else ("invalid", "")
        for kind in ("all", row["kind"]):
            groups[row["system"], kind].append(row)
    results = []
    for (system, kind), rows in sorted(groups.items()):
        counts = {v: sum(r["rating"] == v for r in rows) for v in (*RATINGS, "invalid")}
        judged = len(rows) - counts["invalid"] - counts["unknown"]
        results.append(dict(mode=info["mode"], offline=info["offline"], system=system,
                            kind=kind, questions=len({r["qid"] for r in rows}),
                            conditions=len(rows), partial=sum(r["partial"] for r in rows),
                            request_issues=sum(r["request_issues"] for r in rows),
                            **counts, judged=judged,
                            preserved_over_all=counts["preserved"]/len(rows),
                            preserved_over_judged=counts["preserved"]/judged if judged else None))
    out.mkdir(parents=True, exist_ok=False)
    write_lines(out/"decisions.jsonl", links)
    save_csv(out/"summary.csv", results)
    print(f"방식별 판정 {len(links)}건. 출력 {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="command")
    prep = sub.add_parser("prepare")
    prep.add_argument("conditions", type=Path)
    prep.add_argument("diagnostics", type=Path)
    run = sub.add_parser("score")
    run.add_argument("folder", type=Path)
    for p in (prep, run):
        p.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            prepare(args.conditions, args.diagnostics, args.out)
        else:
            score(args.folder, args.out)
    except (OSError, ValueError, csv.Error, KeyError, TypeError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
