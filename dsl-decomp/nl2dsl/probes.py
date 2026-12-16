"""E02. 기존 DSL이 새 양성 문서는 남기고 대조 문서는 제외하는지 확인한다."""
import argparse
from pathlib import Path

from gemma_es.config import load_concepts
from .experiment import (replay_arms, DATA, PROXY, MiniIndex, PlanError, compile_one,
                         decompose, digest, dump, inputs, read, require, save_csv)


def mini_pair(docs, bodies):
    index = MiniIndex(docs)
    results = {}
    for arm, body in bodies.items():
        try:
            results[arm] = [r["_id"] for r in index.search(body)["hits"]["hits"]]
        except ValueError:
            results[arm] = None
    return results


def replay_probes(out, run_pair, backend, responses=None, *, concepts=None):
    out = Path(out)
    require(not out.exists(), "기존 출력 경로")
    folder = Path(responses).resolve() if responses else PROXY
    qs, saved, model = inputs(folder)
    cases = read(DATA/"probes.jsonl")
    probes = {r["qid"]:r for r in cases}
    require(len(cases) == len(probes) and all(q["qid"] in probes for q in qs), "대조 자료 누락·중복")
    rows = []
    for item in qs:
        q = item["qid"]
        case = probes[q]
        docs = [case[k] for k in ("keep", "drop")]
        pos, neg = [doc["_id"] for doc in docs]
        require(pos != neg and all(d["tenant"]=="a" for d in docs), "대조 자료 확인 필요")
        bodies, errors = {}, {}
        try:
            decompose(saved[q, "D"])
        except PlanError:
            errors.update(AD="invalid_D", BD="invalid_D")
        for arm in replay_arms(folder):
            if arm in errors:
                continue
            try:
                bodies[arm] = compile_one(item["query"], arm, saved.get((q,arm)), concepts=concepts)[0]
            except (ValueError, TypeError, RecursionError, OverflowError):
                if arm == "raw":
                    raise
                errors[arm] = "rejected"
        result = run_pair(docs, bodies)
        require(set(result) == set(bodies) and result["raw"] is not None, "대조 실행 불완전")
        for arm in replay_arms(folder):
            ids = result.get(arm)
            status = errors.get(arm, "ok" if ids is not None else "query_error")
            hits = ids or []
            require(set(hits) <= {pos, neg} and len(hits) == len(set(hits)), "테스트 외 문서 또는 중복")
            rows.append(dict(qid=q, arm=arm, status=status, executed=int(status=="ok"),
                             kept=int(pos in hits), leaked=int(neg in hits),
                             empty=int(status=="ok" and not hits), passed=int(hits==[pos])))
    out.mkdir(parents=True, exist_ok=False)
    summaries = []
    for arm in replay_arms(folder):
        sub = [r for r in rows if r["arm"]==arm]
        summaries.append(dict(arm=arm, questions=len(sub),
                              **{k:sum(r[k] for r in sub)
                                 for k in ("executed","kept","leaked","empty","passed")}))
    save_csv(out/"probes.csv",rows)
    save_csv(out/"summary.csv",summaries)
    provenance = dict(model=model, backend=backend, probes=digest(cases),
                      qids=[q["qid"] for q in qs], responses=digest(sorted(saved.items())))
    if concepts is not None:
        provenance["concept_groups_sha256"] = digest(concepts)
    (out/"COMPLETE.json").write_text(dump(provenance), encoding="utf-8")
    for r in summaries:
        print(r)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--responses", type=Path)
    p.add_argument("--concepts", type=Path, help="검색 재생 시 적용할 개념별 표기 그룹 JSON")
    args = p.parse_args()
    concepts = load_concepts(args.concepts) if args.concepts else None
    replay_probes(args.out, mini_pair, "MiniIndex", args.responses, concepts=concepts)


if __name__ == "__main__":
    main()
