"""통제 실험의 실행 전 명세와 완료 검증. 해시는 파일 혼합을 검출하며 서명이 아니다."""
from datetime import date
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import re
import secrets

from gemma_es.direct import PROMPT as DIRECT
from gemma_es.dsl import access_filters
from gemma_es.fusion import fuse
from gemma_es.planner import PROMPT as PLANNED
from pilot.evaluate import ids, records, require, valid_id

ARMS = ["raw", "direct", "single", "planned"]
FILES = ("runs.jsonl", "diagnostics.jsonl")


def digest(data):
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False,
                     separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _save(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def start(root, cfg, items, ref, acl, args):
    """질문 내용·설정·권한은 해시만 기록한다. 실제 모델 리비전과 색인은 따로 고정한다."""
    questions = [(qid, query) for qid, query, _ in items]
    qids = [qid for qid, _ in questions]
    ids(qids, "qid")
    require(qids and args.mode in ("bm25", "hybrid"), "통제 실험 입력 필요")
    snapshot = getattr(args, "snapshot", None)
    manifest = dict(schema=3, profile="controlled", as_of=ref.isoformat(), offline=args.demo,
                    run_id=secrets.token_hex(16),
                    audit_plans=getattr(args, "audit_plans", False),
                    modes=["bm25", "hybrid"] if args.mode == "hybrid" else ["bm25"],
                    qids=qids, arms=ARMS, pool_k=args.pool_k, k=args.k,
                    questions_sha256=digest(questions), config_sha256=digest(cfg),
                    gold_sha256=getattr(args, "gold_sha256", None),
                    snapshot_sha256=digest(snapshot) if snapshot is not None else None,
                    prompt_sha256={"direct": file_hash(DIRECT), "planned": file_hash(PLANNED)},
                    acl_sha256=digest(access_filters(cfg, acl)),
                    rrf_k=cfg["rrf_k"], weights={key: cfg["weights"][key] for key in ("bm25", "dense")},
                    max_goals=cfg.get("max_goals", 3))
    _save(Path(root) / "MANIFEST.json", manifest)
    return manifest


def _read(path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(obj, dict), f"{path.name} 객체 필요")
    return obj


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def _row(m, mode, row, d, where):
    def check(ok, reason):
        require(ok, f"{where} {reason}")

    hybrid = mode == "hybrid"
    arm, raw = row["system"], row["system"] == "raw"
    check(row["run_id"] == d["run_id"] == m["run_id"], "다른 실행 결과가 섞였습니다.")
    check(d["mode"] == mode and d["profile"] == "controlled" and row["controlled_version"] == 3 and
          d["offline"] is m["offline"] and d["as_of"] == m["as_of"], "실행 조건 불일치")
    routes, dense, lexical = d["route_ids"], d["dense_ids"], d["lexical_ids"]
    slots, counts, issues, reuse = d["request_sizes"], d["returned"], d["issues"], d["reused"]
    check(all(isinstance(a, dict) for a in (routes, slots, counts, issues, reuse)), "경로 형식 오류")
    failure = d["plan_failure"]
    check(failure is None or (not raw and valid_id(failure)), "계획 오류 상태 불일치")
    if failure:
        check(d["plan_sha256"] is None and d["dsl_sha256"] is None, "실패한 계획 해시 오류")
    else:
        check(_sha(d["plan_sha256"]) and _sha(d["dsl_sha256"]), "계획 해시 누락")
    if m["audit_plans"] and not failure:
        review = d["review"]
        check(digest(review["plan"]) == d["plan_sha256"] and digest(review["dsl"]) == d["dsl_sha256"],
              "검수용 계획·DSL 불일치")
    else:
        check("review" not in d, "요청하지 않은 검수 자료 포함")
    check(isinstance(d["unresolved"], bool) and isinstance(d["warnings"], list), "진단 누락")
    goals = set(routes) | set(reuse)
    allowed = {"bm25:0"} if raw else {f"bm25:{i+1}" for i in range(len(goals))}
    check(set(issues) <= set(routes) and not (raw and issues) and
          not set(reuse).intersection(routes) and set(reuse.values()) <= set(routes) and
          (not goals if failure else goals == allowed and 1 <= len(goals)
           <= (m["max_goals"] if arm == "planned" else 1)), "목적별 요청 불일치")

    # 모든 어휘 요청이 실패한 경우 공통 Dense를 합치거나 비용에 포함하지 않는다.
    used = hybrid and len(routes) > len(issues)
    n_dense = m["pool_k"] // 2 if hybrid else 0
    expected = {}
    if routes:
        quotient, remainder = divmod(m["pool_k"] - n_dense, len(routes))
        for i, r in enumerate(sorted(routes)):
            expected[r] = quotient + int(i < remainder)
    if used:
        expected["dense:0"] = n_dense
    check(slots == expected and set(slots) == set(counts) and
          all(type(slots[r]) is int and type(counts[r]) is int and
              0 <= counts[r] <= slots[r] for r in slots), "경로별 슬롯 불일치")
    for name, documents in routes.items():
        ids(documents, where)
        check(len(documents) == counts[name] and (name not in issues or not documents),
              "경로별 결과 수 불일치")
    ids(dense, where)
    ids(lexical, where)
    check(len(dense) == counts.get("dense:0", 0) and d["dense_shared"] is used and
          d["plan_shared"] is (hybrid and not raw) and
          (not hybrid or d["before_dense"] == lexical), "공유 결과 불일치")
    interleaved = (doc for group in zip_longest(*(routes[r] for r in sorted(routes)))
                   for doc in group if doc is not None)
    check(list(dict.fromkeys(interleaved)) == lexical and d["lexical_candidates"] == len(lexical),
          "어휘 순위 불일치")
    partial = failure or issues or d["unresolved"] or (not raw and any(not v for v in routes.values()))
    status = "partial" if partial else ("raw" if raw else "ok")
    check(row["status"] == d["status"] == status, "검색 상태 불일치")
    owner = int(hybrid and raw)
    logical = dict(searches=len(slots), llm_calls=int(not raw), embedding_calls=int(used),
                   requested_slots=sum(slots.values()), returned_slots=sum(counts.values()))
    physical = dict(chat=int(not hybrid and not raw), embed=owner, search=len(routes) + owner)
    check(all(type(row[key]) is int and row[key] == val for key, val in logical.items()) and
          d["physical_calls"] == physical and all(type(v) is int for v in d["physical_calls"].values()),
          "검색 비용 또는 호출 수 불일치")
    candidates = _fused(m, lexical, dense) if used else lexical
    check(row["candidates"] == candidates and row["ranked"] == candidates[:m["k"]], "후보 또는 최종 순위 불일치")


def _fused(m, lexical, dense):
    def response(values):
        hits = []
        for value in values:
            index, doc = value.split("/", 1)
            hits.append({"_index": index, "_id": doc, "_source": {}})
        return {"hits": {"hits": hits}}

    sources = {"bm25:0": response(lexical), "dense:0": response(dense)}
    result = fuse(dict(m, top_k=m["pool_k"]), sources)
    return [h["_index"] + "/" + h["_id"] for h in result]


def _check(root, pool, k, complete):
    m = _read(root / "MANIFEST.json")
    require(m["schema"] == 3 and m["profile"] == "controlled" and m["arms"] == ARMS and
            re.fullmatch("[0-9a-f]{32}", m["run_id"]) and
            m["modes"] in (["bm25"], ["bm25", "hybrid"]) and type(m["offline"]) is bool and
            type(m["pool_k"]) is int and type(m["k"]) is int and 1 <= m["k"] <= m["pool_k"] and
            (pool is None or pool == m["pool_k"]) and (k is None or k == m["k"]), "통제 실험 명세 또는 평가 예산 불일치")
    require(ids(m["qids"], "qid"), "빈 질문 목록")
    require(type(m["audit_plans"]) is bool and date.fromisoformat(m["as_of"]).isoformat() == m["as_of"]
            and all(_sha(m[name]) for name in ("config_sha256", "questions_sha256", "acl_sha256"))
            and all(v is None or _sha(v) for v in (m["snapshot_sha256"], m["gold_sha256"]))
            and all(_sha(m["prompt_sha256"][name]) for name in ("direct", "planned")),
            "실행 명세 해시 또는 기준일 오류")
    paths = ["MANIFEST.json"] + [f"{mode}/{name}" for mode in m["modes"] for name in FILES]
    marker = dict(rows_per_mode=len(m["qids"]) * len(ARMS),
                  sha256={p: file_hash(root / p) for p in paths})
    if complete:
        require(_read(root / "COMPLETE.json") == marker, "통제 실험의 완료 기록과 파일이 다릅니다.")
    shared, plans = {}, {}
    for mode in m["modes"]:
        expected = {(q, a) for q in m["qids"] for a in ARMS}
        runs, diags = [records(root / mode / name) for name in FILES]
        for r, t in zip_longest(runs, diags):
            require(r and t, f"{mode} 실행·진단 행 수 불일치")
            row, where = r
            d, _ = t
            key = qid, arm = row["qid"], row["system"]
            require(key in expected and key == (d["qid"], d["system"]), f"{where} 중복 또는 진단과 불일치")
            expected.remove(key)
            _row(m, mode, row, d, where)
            signature = [d[k] for k in ("plan_failure", "reused", "unresolved", "warnings")]
            signature += [sorted(d["route_ids"]), d.get("plan_sha256"), d.get("dsl_sha256")]
            require(plans.setdefault(key, signature) == signature, f"{where} 검색 모드 간 계획 불일치")
            if d["dense_shared"]:
                require(shared.setdefault(qid, d["dense_ids"]) == d["dense_ids"], f"{where} 공통 Dense 순위 불일치")
        require(not expected, f"{mode} 예정된 질문·시스템 결과 누락 {len(expected)}건")
    return m, marker


def _verify(root, pool=None, k=None, *, complete):
    try:
        return _check(Path(root), pool, k, complete)
    except (KeyError, TypeError, RuntimeError, OSError, AttributeError) as exc:
        raise ValueError("통제 실험 기록이 누락되었거나 형식이 잘못되었습니다.") from exc


def finish(root):
    """파일을 모두 닫고 실행 명세와 대조한 뒤에만 완료 표시를 쓴다."""
    _, marker = _verify(root, complete=False)
    _save(Path(root) / "COMPLETE.json", marker)


def validate(root, pool=None, k=None):
    """채점에 사용할 정확한 예산과 전체 비교 행의 무결성을 확인한다."""
    return _verify(root, pool, k, complete=True)[0]
