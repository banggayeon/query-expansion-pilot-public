"""Paired, one-block v2 evaluation. Never sends queries or changes rankings."""
import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean, median

from .evaluate import (COSTS, SLOTS, evaluate, ids, load_gold, records, require, save_csv)

FIELDS = COSTS + SLOTS
HEXDIGEST = re.compile("[0-9a-f]{64}")
ARMS = {"H1": ("current", "direct"), "H3": ("single", "planned"),
        "H4": ("bm25", "hybrid", "dense"), "H5": ("planned", "planned_checked")}


def index_file(path, gold, system=None):
    out = {}
    for r, w in records(path):
        if system is not None and r.get("system") != system:
            continue
        q = r.get("qid")
        require(isinstance(q, str) and q in gold and q not in out, f"{w} qid 중복/오류")
        out[q] = r
    require(out.keys() == gold.keys(), f"{path} {system} 질의 또는 시스템 전체 누락")
    return out


def read_arm(root, system, gold, cap, k):
    path = root / "runs.jsonl"
    metrics = {r["qid"]:r for r in evaluate(gold, path, system, cap, k)
               if r["system"] == system}
    rows = index_file(path, gold, system)
    return rows, metrics


def strict_trace(row, log):
    q = row["qid"]
    require(row.get("status") is not None and row["status"] == log.get("status"),
            f"{q} 상태 불일치")
    for key, field in (("request_sizes","requested_slots"), ("returned","returned_slots")):
        parts = log.get(key)
        require(isinstance(parts,dict) and parts and
                all(type(n) is int and n >= 0 for n in parts.values()) and
                sum(parts.values()) == row[field], f"{q} 경로 슬롯 불일치")
    require(log["returned"].keys() == log["request_sizes"].keys() and
            all(n <= log["request_sizes"][r] for r,n in log["returned"].items()),
            f"{q} 잘못된 경로 예산")
    require(log.get("mode") in {"bm25","hybrid","dense"} and log.get("as_of") and
            type(log.get("offline")) is bool, f"{q} 실행 환경 누락")


def verify_pair(a,b,trace,k):
    q = a["qid"]
    check = trace.get("check", {})
    for key in ("candidates","requested_slots","returned_slots","searches","embedding_calls","status"):
        require(key in a and key in b and a[key] == b[key], f"{q} H5 불일치 {key}")
    depth = check.get("depth")
    require(depth in (10,20), f"{q} 검증 깊이 누락")
    old, new, pool = a["ranked"], b["ranked"], a["candidates"]
    require(old == pool[:k] and len(old) == len(new) and
            set(new[:depth]) <= set(pool[:depth]) and old[depth:] == new[depth:] and
            (depth > k or set(old) == set(new)), f"{q} 검증 범위 밖 변경")
    require(check.get("status") in ("reviewed","incomplete","not_run") and
            check["status"] == b.get("check_status") and check.get("changed") is (old != new),
            f"{q} 검증 상태 불일치")
    calls = check.get("calls")
    require(type(calls) is int and 0 <= calls <= depth//5 and
            b["llm_calls"] - a["llm_calls"] == calls and
            b["latency_ms"] >= a["latency_ms"], f"{q} 검증 비용 오류")
    require((calls > 0 or check["status"] != "reviewed"), f"{q} 검토 상태 불일치")
    require(calls or old == new, f"{q} 무호출 순서 변경")
    require(check["status"] != "not_run" or calls == 0, f"{q} 미실행 호출")
    return depth


def available(goldsets, docs, k):
    return int(any(len(s) <= k and s <= set(docs) for s in goldsets))


def analyze(goldpath, root, kind, cap=40, k=10):
    require(0 < k <= cap, "0 < k <= pool-k 필요")
    gold = load_gold(goldpath,k)
    labels = index_file(goldpath,gold)
    arms = ARMS[kind]
    mode_test = kind == "H4"
    if mode_test:
        require((root/"COMPLETE.json").is_file(), "H4 완료 표시 없음")
        manifest = json.loads((root/"COMPLETE.json").read_text(encoding="utf-8"))
        require(manifest.get("n") == len(gold) and manifest.get("pool_k") == cap and
                manifest.get("k") == k and set(manifest.get("modes",[])) == set(arms),
                "H4 매니페스트 문항 수·모드·깊이 오류")
        plans = index_file(root/"planning.jsonl",gold)
    data, logs = {}, {}
    for name in arms:
        folder = root/name if mode_test else root
        system = "planned" if mode_test else name
        data[name] = read_arm(folder,system,gold,cap,k)
        if kind != "H1":
            trace_arm = "planned" if kind == "H5" else system
            logs[name] = index_file(folder/"diagnostics.jsonl",gold,trace_arm)
    details, environments = [], set()
    for q,(group,sets,conflicts) in gold.items():
        left,right = arms[:2]
        a,b = data[left][0][q], data[right][0][q]
        x,y = data[left][1][q], data[right][1][q]
        for name in arms:
            r = data[name][0][q]
            require(r.get("requested_slots") == cap, f"{q} {name} 요청 슬롯 미기록 또는 불일치")
            for key in ("latency_ms","llm_calls","searches","embedding_calls"):
                require(key in r, f"{q} {name} 비용 누락 {key}")
            if kind != "H1":
                log=logs[name][q]
                strict_trace(r,log)
                environments.add((log["as_of"],log["offline"],"H4" if mode_test else log["mode"]))
                require(not mode_test or log["mode"] == name, f"{q} 모드 불일치")
        judged = ids(labels[q]["judged"], q) if "judged" in labels[q] else frozenset()
        # judged certifies pooled documents and the applicable alternative evidence sets.
        def upper(r,s):
            return int(s["hit"] or bool(set(r["ranked"])-judged))
        top=min(k,3)
        common = min(x["n_ranked"],y["n_ranked"]) >= top and conflicts is not None
        audited = common and set(a["ranked"][:top]+b["ranked"][:top]) <= judged
        d = dict(kind=kind,group=group,qid=q,left=left,right=right,
                 hit_left=x["hit"],hit_right=y["hit"],delta=y["hit"]-x["hit"],
                 delta_lo=y["hit"]-upper(a,x),delta_hi=upper(b,y)-x["hit"],
                 first_left=x["first_complete_rank"],first_right=y["first_complete_rank"],
                 delta_rr=y["reciprocal_complete"]-x["reciprocal_complete"],
                 early_left=x["complete_early"],early_right=y["complete_early"],
                 empty_left=int(not a["ranked"]),empty_right=int(not b["ranked"]),
                 filled_left=int(len(a["ranked"])>=top),filled_right=int(len(b["ranked"])>=top),
                 common_full=int(common),audited_full=int(audited),
                 conflict_left=x["conflict"] if common else None,
                 conflict_right=y["conflict"] if common else None,
                 status_left=x["status"],status_right=y["status"],
                 pool_left=x["feasible_pool_hit"],pool_right=y["feasible_pool_hit"])
        for r,side,name in ((a,"left",left),(b,"right",right)):
            d["unjudged_"+side] = len(set(r["ranked"])-judged)
            if name in logs:
                recovery=ids(logs[name][q].get("recovery_only"),q)
                require(not recovery.intersection(r["candidates"]) and
                        len(recovery)+len(r["candidates"])<=r["returned_slots"],
                        f"{q} 복귀 전용 ID 중복/초과")
                d["with_recovery_"+side]=available(sets,set(r["candidates"])|recovery,k)
                d["goals_"+side]=len(logs[name][q]["goals"])
        for field in FIELDS:
            d["delta_"+field] = b[field]-a[field] if field in a and field in b else None
        if kind == "H5":
            depth=verify_pair(a,b,logs[left][q],k)
            d.update(check_status=b["check_status"],depth=depth,
                     can_change_set=int(depth>k and len(a["candidates"])>k),
                     changed=int(a["ranked"]!=b["ranked"]))
        if mode_test:
            p=plans[q]
            for field in ("as_of","offline","config_sha256"):
                require(p.get(field)==manifest.get(field),f"{q} 고정 설정 불일치 {field}")
            require(all(logs[n][q].get(field)==p.get(field) for n in arms
                        for field in ("as_of","offline","config_sha256","plan_failure")),
                    f"{q} 모드 설정 불일치")
            for field in ("plan_sha256","context_sha256"):
                hashes=[logs[name][q].get(field) for name in arms]
                failed=(field=="plan_sha256" and all(data[n][0][q]["status"]=="fallback_raw" for n in arms))
                require(field in p and p[field] == hashes[0] and all(h==hashes[0] for h in hashes) and
                        ((failed and hashes[0] is None) or
                         (not failed and isinstance(hashes[0],str) and HEXDIGEST.fullmatch(hashes[0]))),
                        f"{q} {field} 불일치 또는 누락")
            require(all(data[n][0][q]["llm_calls"] == 0 for n in arms),f"{q} 계획 재호출")
            require(p.get("status")==("ok" if p.get("plan_sha256") else "fallback_raw") and
                    bool(p.get("plan_failure")) == (p.get("plan_sha256") is None),
                    f"{q} 계획 상태 불일치")
            require(p.get("llm_calls")==1, f"{q} 공통 계획 비용 확인")
            dense=data["dense"][0][q]
            l,h,s = (set(r["candidates"]) for r in (a,b,dense))
            d.update(common_plan_calls=p["llm_calls"],common_plan_ms=p["latency_ms"],
                     dense_status=dense["status"],dense_hit=data["dense"][1][q]["hit"],dense_pool=available(sets,s,k),
                     plan_ok=int(logs[left][q]["plan_sha256"] is not None),
                     extra_dense_success=int(not d["pool_left"] and available(sets,s,k)),
                     extra_union_only=int(not d["pool_left"] and not available(sets,s,k)
                                          and available(sets,l|s,k)),
                     hybrid_pool_gain=int(d["pool_right"]>d["pool_left"]),
                     hybrid_pool_loss=int(d["pool_right"]<d["pool_left"]))
        details.append(d)
    require(len(environments)<=1,"실행 기준일, 모의/실제 또는 모드가 다릅니다")
    if kind=="H5":
        require(len({r["depth"] for r in details})==1,"검토 깊이 혼합")
    return details


def summary(rows):
    for group in ["__ALL__"]+sorted({d["group"] for d in rows}):
        data=[d for d in rows if group=="__ALL__" or d["group"]==group]
        out=dict(kind=data[0]["kind"],group=group,left=data[0]["left"],right=data[0]["right"],n=len(data))
        for key in ("hit_left","hit_right","delta","delta_lo","delta_hi","delta_rr","early_left",
                    "early_right","pool_left","pool_right","empty_left","empty_right",
                    "filled_left","filled_right","with_recovery_left","with_recovery_right"):
            if key in data[0]:
                out["mean_"+key]=mean(d[key] for d in data)
        for key,val in (("wins",1),("losses",-1),("ties",0)):
            out[key]=sum(d["delta"]==val for d in data)
        for flag in ("common_full","audited_full"):
            sub=[d for d in data if d[flag]]
            out["n_"+flag]=len(sub)
            for key in ("conflict_left","conflict_right"):
                out[flag+"_"+key]=mean(d[key] for d in sub) if sub else None
            for label,sign in (("removed",1),("added",-1)):
                out[flag+"_"+label]=sum(d["conflict_left"]-d["conflict_right"]==sign for d in sub) if sub else None
        for field in FIELDS:
            arr=[d["delta_"+field] for d in data]
            out["mean_delta_"+field]=mean(arr) if None not in arr else None
            if field=="latency_ms":
                out["median_delta_latency_ms"]=median(arr)
                out["p95_delta_latency_ms"]=sorted(arr)[math.ceil(.95*len(arr))-1]
        for side in ("left","right"):
            out["unjudged_"+side]=sum(d["unjudged_"+side] for d in data)
            for status in ("partial","fallback_raw","fallback"):
                out[side+"_"+status]=sum(d["status_"+side]==status for d in data)
        for key in ("plan_ok","dense_hit","dense_pool","extra_dense_success","extra_union_only",
                    "hybrid_pool_gain","hybrid_pool_loss","changed","can_change_set"):
            if key in data[0]:
                out["n_"+key]=sum(d[key] for d in data)
        if "common_plan_calls" in data[0]:
            out["common_plan_calls"]=sum(d["common_plan_calls"] for d in data)
            out["mean_common_plan_ms"]=mean(d["common_plan_ms"] for d in data)
        if "check_status" in data[0]:
            for status in ("not_run","reviewed","incomplete"):
                out["n_"+status]=sum(d["check_status"]==status for d in data)
            out["additional_llm_calls"]=sum(d["delta_llm_calls"] for d in data)
        yield out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("gold",type=Path)
    p.add_argument("run",type=Path)
    p.add_argument("--kind",choices=sorted(ARMS),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--pool-k",type=int,default=40)
    p.add_argument("--k",type=int,default=10)
    a=p.parse_args()
    try:
        rows=analyze(a.gold,a.run,a.kind,a.pool_k,a.k)
        sums=list(summary(rows))
        a.out.mkdir(parents=True,exist_ok=False)
        save_csv(a.out/"pairs.csv",rows)
        save_csv(a.out/"paired_summary.csv",sums)
        print(a.kind, sums[0])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.error(str(exc))

if __name__=="__main__":
    main()
