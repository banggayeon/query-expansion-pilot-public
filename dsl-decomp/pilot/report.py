"""v3 실행 폴더 전체를 검증하고 원문 대비 결과와 방식 간 대응 비교를 한 번에 만든다."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .attribution import write_attribution
from .evaluate import _evaluate_rows, load_gold, records, require, save_csv, summaries
from .run_contract import validate, file_hash


def _pairs(m, mode, details, traces):
    scored = {(s["qid"], s["system"]): s for s in details}
    by_key = {(d["qid"], d["system"]): d for d in traces}
    for base, trial in (("direct", "single"), ("single", "planned")):
        for qid in m["qids"]:
            left, right = scored[qid, base], scored[qid, trial]
            d = by_key[qid, trial]
            yield dict(qid=qid, mode=mode, baseline=base, trial=trial,
                       base_status=left["status"], trial_status=right["status"],
                       trial_goals=len(d["route_ids"])+len(d["reused"]),
                       trial_lexical_requests=len(d["route_ids"]),
                       base_hit=left["hit"], trial_hit=right["hit"],
                       delta=right["hit"]-left["hit"],
                       pool_delta=right["pool_hit"]-left["pool_hit"])


def _section(mode, target, pairs, k):
    lines = [f"## {mode}", "", f"| 방식 | 문항 | 적중@{k} | 원문 대비 획득 / 손실 | 빈 결과 | 생성 실패 | partial | Dense 보완 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    labeled = []
    with (target/"attribution_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["group"] == "__ALL__":
                if int(r["labeled"]):
                    labeled.append(r)
                rescue = r["dense_rescue"] or "—"
                lines.append(f'| {r["system"]} | {r["n"]} | {r["hit"]} | {r["gain"]} / {r["loss"]} | '
                             f'{r["empty"]} | {r["plan_failed"]} | {r["partial"]} | {rescue} |')
    lines += ["", "생성 실패는 partial에 포함된다. Dense 보완은 해당 실행의 어휘 후보만으로 근거를 모두 확보하지 못했으나 결합 후 적중한 건수다.", ""]
    if labeled:
        lines += [f"| 방식 | 오답 표기 문항 | 지정 오답 포함@{k} | 지정 오답 없이 적중@{k} | 오답 노출 후 빈 결과로 변경 |",
                  "|---|---:|---:|---:|---:|"]
        for r in labeled:
            lines.append(f'| {r["system"]} | {r["labeled"]} | {r["conflict"]} | {r["strict"]} | {r["conflict_to_empty"]} |')
        lines += ["", "원문 검색과 비교한다. 지정 오답 목록에 없는 문서는 미판정일 수 있다.", ""]
    else:
        lines += ["오답 목록이 없어 오답 혼입은 평가하지 않았다.", ""]
    for trial in ("single", "planned"):
        subset = [r for r in pairs if r["trial"] == trial]
        d = Counter(r["delta"] for r in subset)
        lines.append(f'- {subset[0]["baseline"]} 대비 {trial} 승패는 {d[1]}승 {d[-1]}패 {d[0]}무')
        if trial == "planned":
            multi = sum(r["trial_goals"] > 1 for r in subset)
            sent = sum(r["trial_lexical_requests"] > 1 for r in subset)
            lines.append(f"- 여러 목적을 생성한 문항 {multi}건, 중복을 합친 뒤 어휘 요청이 여러 개인 문항 {sent}건")
    return lines + [""]


def build(root, gold_path, out, *, pool=None, k=None):
    m = validate(root, pool, k)
    pool, k = m["pool_k"], m["k"]
    require(not out.exists(), "보고서는 새 폴더에만 생성합니다.")
    gold_hash = file_hash(gold_path)
    require(not m["gold_sha256"] or m["gold_sha256"] == gold_hash, "사전 고정한 정답과 다릅니다.")
    gold = load_gold(gold_path, k)
    require(set(gold) == set(m["qids"]), "정답과 실행 질문이 일치하지 않습니다.")
    lines = ["# 검색 후보 비교", "",
             f'{"합성 데모" if m["offline"] else "외부 어댑터 실행"} · 기준일 {m["as_of"]} · 질문 {len(gold)}건 · 후보 예산 {pool} · 최종 {k}건', ""]
    if not m["gold_sha256"]:
        lines += ["정답 해시는 채점 시점에 기록했다. 실행 전 고정 여부는 확인할 수 없다.", ""]
    if not m["snapshot_sha256"]:
        lines += ["색인·모델 버전 식별자가 지정되지 않았다.", ""]
    costs = Counter()
    seal = file_hash(root/"COMPLETE.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp)/"report"
        dest.mkdir()
        for mode in m["modes"]:
            target = dest/mode
            target.mkdir()
            entries = list(records(root/mode/"runs.jsonl"))
            traces = [d for d, _ in records(root/mode/"diagnostics.jsonl")]
            for d in traces:
                costs.update(d["physical_calls"])
            details = _evaluate_rows(gold, entries, "raw", pool, k)
            save_csv(target/"summary.csv", list(summaries(details, pool, k)))
            save_csv(target/"per_query.csv", details)
            write_attribution(gold, [r for r, _ in entries], traces, k, target)
            pairs = list(_pairs(m, mode, details, traces))
            save_csv(target/"pairs.csv", pairs)
            lines.extend(_section(mode, target, pairs, k))
        lines += ["## 해석 범위", "",
                  "direct와 single은 사용할 수 있는 연산자가 다르다. single과 planned도 각각 생성하므로 이 표는 구현과 정책을 비교한다. 분해 자체의 효과는 고정 조건 실험에서 따로 본다.",
                  "", "공통 Dense는 접근 범위만 적용한다. 필수 조건 위반과 오답 혼입은 attribution.csv와 조건별 검수에서 확인한다.",
                  "", f'공유를 제외한 호출 시도 합계는 계획 {costs["chat"]}회, 임베딩 {costs["embed"]}회, 검색 {costs["search"]}회다. 모의 실행은 실제 서비스에 요청하지 않는다.', ""]
        (dest/"REPORT.md").write_text("\n".join(lines), encoding="utf-8")
        meta = dict(complete_sha256=seal, gold_sha256=gold_hash, physical_calls=costs,
                    gold_predeclared=bool(m["gold_sha256"]), baseline="raw", **{
                        key:m[key] for key in ("run_id", "profile", "modes", "k", "pool_k", "offline", "as_of")})
        (dest/"provenance.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        require(validate(root, pool, k) == m and file_hash(root/"COMPLETE.json") == seal
                and file_hash(gold_path) == gold_hash, "채점 중 원본 변경")
        dest.rename(out)
    return meta


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--gold", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--pool-k", type=int)
    cli.add_argument("--k", type=int)
    args = cli.parse_args()
    if bool(args.gold) != bool(args.out):
        cli.error("--gold와 --out은 함께 지정합니다. 둘 다 생략하면 실행 검증만 합니다.")
    try:
        if args.gold:
            build(args.root, args.gold, args.out, pool=args.pool_k, k=args.k)
            print(args.out/"REPORT.md")
        else:
            m = validate(args.root, args.pool_k, args.k)
            print(f'검증 완료 · 질문 {len(m["qids"])}건 · 방식 {len(m["arms"])}개 · 모드 {m["modes"]}')
    except (ValueError, OSError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
