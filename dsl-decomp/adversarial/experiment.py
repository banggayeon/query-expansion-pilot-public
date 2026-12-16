"""재생 시 cases.jsonl만 입력으로 사용한다. 실행 오류를 검색 실패로 세지 않는다."""
import argparse
from collections import Counter
import csv
from datetime import date
import json
from pathlib import Path

from gemma_es.config import ROOT, load_config
from gemma_es.engine import SearchEngine
from gemma_es.transport import Clients
from . import deterministic, elastic, hybrid, logic, semantic

HERE = Path(__file__).parent
INPUT = HERE / "cases.jsonl"
OFFLINE = dict(A=deterministic.run, L=logic.run, H=hybrid.run, V=semantic.run)


def generate():
    rows = (deterministic.cases() + logic.cases() + hybrid.cases()
            + semantic.cases() + elastic.cases())
    for i, key in enumerate(("L03", "L10", "L15", "L18"), 1):
        src = next(c for c in rows if c["id"] == key)
        live = {k: v for k, v in src.items() if k not in ("plan", "reference", "cause")}
        rows.append(dict(live, id=f"M{i:02}", tier="C", group="Gemma 계획", source=key,
                         hypothesis="실제 계획에서도 발생하는가? " + src["hypothesis"]))
    return rows


def passed(c, ids):
    return any(set(s) <= set(ids) for s in c["sets"]) and not set(c["conflicts"]) & set(ids)


def live_plan(c, config, es):
    # 승인된 사내 모델에서 계획만 한 번 받아 동일한 ES 비교기로 재생한다.
    model = load_config(config)
    cfg = load_config(ROOT / "config.example.json")
    plan = SearchEngine(cfg, Clients(model)).plan(c["query"], as_of=date.fromisoformat(c["as_of"]))
    result = es.run(dict(c, plan=plan, risk="실제 계획 추가 검토 필요"))
    result["observed"] += " " + json.dumps(plan, ensure_ascii=False)
    return result


def evaluate(c, es=None, nori=False, model=None, transfer=False):
    prefix = c["id"][0]
    if transfer or (es and (prefix == "E" or (prefix == "N" and nori))):
        engine, r = "ES", es.run(c)
    elif prefix == "M" and es and model:
        engine, r = "Gemma+ES", live_plan(c, model, es)
    elif prefix in OFFLINE:
        engine = dict(A="Resolver", L="MiniIndex", H="MiniIndex", V="verify")[prefix]
        r = OFFLINE[prefix](c)
    else:
        need = dict(E="ES 8.15", N="analysis-nori", M="Gemma 4 + ES 8.15")[prefix]
        engine, r = "-", dict(status="UNRUN", cause=need, observed=need + " 필요")
    row = dict(id=c["id"], tier=c["tier"], group=c["group"], engine=engine,
               query=c["query"], status=r["status"], cause=r["cause"], observed=r["observed"])
    if "raw" in r:
        raw, hit = passed(c, r["raw"]), passed(c, r["hits"])
        if hit != (r["status"] == "PASS"):
            raise AssertionError(c["id"])
        row.update(k=r["k"], baseline="before" if prefix == "V" else "raw",
                   base_pass=int(raw), final_pass=int(hit), delta=int(hit)-int(raw))
    for key in ("raw", "hits"):
        if key in r:
            row[key] = json.dumps(r[key], ensure_ascii=False)
    return row


def save(path, rows):
    keys = "id tier group engine query status cause k baseline raw hits base_pass final_pass delta observed"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys.split(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(path, dict(Counter(r["status"] for r in rows)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--es-port", type=int)
    parser.add_argument("--nori", action="store_true")
    parser.add_argument("--gemma-config")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (args.nori or args.gemma_config) and not args.es_port:
        parser.error("--es-port 필요")
    if args.generate:
        INPUT.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in generate()),
                         encoding="utf-8")
    cases = [json.loads(s) for s in INPUT.read_text(encoding="utf-8").splitlines()]
    es = elastic.Local(args.es_port) if args.es_port else None
    rows = [evaluate(c, es, args.nori, args.gemma_config) for c in cases]
    extra = [evaluate(c, es, transfer=True) for c in cases if es and c["id"][0] in "LH"]
    args.out.mkdir(exist_ok=True, parents=True)
    save(args.out / "results.csv", rows)
    if extra:
        save(args.out / "es_transfer.csv", extra)


if __name__ == "__main__":
    main()
