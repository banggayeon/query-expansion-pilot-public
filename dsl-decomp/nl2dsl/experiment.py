"""E01. 기본 실행은 저장한 합성 질문 응답을 로컬에서만 재생한다."""
import argparse
import json
from itertools import combinations
from pathlib import Path
from time import perf_counter

from gemma_es.config import load_concepts, load_config
from gemma_es.demo import ACL, REF, example_config
from gemma_es.direct import DirectEngine
from gemma_es.engine import SearchEngine
from gemma_es.fusion import _hits
from gemma_es.planner import PlanError, check_query, parse_response
from gemma_es.transport import Clients
from pilot.evaluate import load_gold, records, require, save_csv
from pilot.run_contract import digest, file_hash
from tests.mini_index import MiniIndex

from .prompts import ARMS, decompose, messages

HOME = Path(__file__).resolve().parent
DATA = HOME / "data"
PROXY = HOME / "proxy"
STAGES = ("D", "A", "B", "AD", "BD")
POOL, K = 10, 3
GENERATION = dict(temperature=0, max_tokens=1800, stream=False)


def dump(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False)


def read(path):
    return [obj for obj, _ in records(path)]


def questions():
    items = read(DATA/"questions.jsonl")
    require(len(items) == 10 and len({q["qid"] for q in items}) == len(items), "질문 수 또는 ID 중복")
    for q in items:
        require(set(q) == {"qid", "query"}, "질문에 추가 정보 포함")
        check_query(q["query"])
    return items


def save(path, rows):
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            print(dump(row), file=f)


def prompt_hash():
    folder = HOME.parent/"gemma_es"/"prompts"
    return digest([p.read_text(encoding="utf-8") for p in [HOME/"prompts.py", folder/"direct_ko.txt", folder/"gemma4_prompt_ko.txt"]])


class TrialChat(Clients):
    """인증·서버 장애는 전파한다. 길이 초과 등 불완전한 생성은 해당 문항 실패로 기록한다."""

    def sample(self, system, user):
        response = self._model_request("chat", {
            "messages":[dict(role="system", content=system), dict(role="user", content=user)],
            **GENERATION})
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise RuntimeError("chat 응답에서 choices 확인 필요")
        first = choices[0]
        msg = first.get("message")
        if not isinstance(msg, dict):
            raise RuntimeError("chat 응답에서 message 확인 필요")
        reason, text = first.get("finish_reason"), msg.get("content")
        if not isinstance(text, str):
            text = ""
        usage = response.get("usage") or {}
        counts = {k:usage[k] for k in ("prompt_tokens","completion_tokens","total_tokens")
                  if isinstance(usage, dict) and type(usage.get(k)) is int}
        return text, reason, counts


def generate(folder, chat, model, limit=10, extra=None):
    """참고 조건 D를 한 번만 생성한다. 원문, 고정 스키마, 해당 D 외에는 모델에 전달하지 않는다."""
    require(1 <= limit <= 10, "문항 수는 1~10")
    cfg, qs = example_config(), questions()[:limit]
    folder.mkdir(parents=True, exist_ok=False)
    stages = {s: [] for s in STAGES}
    # 모델 접속 실패 시 실험을 중단한다. 부정확한 JSON은 최초 응답 그대로 저장한다.
    with (folder/"calls.jsonl").open("x", encoding="utf-8") as log:
        for n, q in enumerate(qs):
            query, qid = q["query"], q["qid"]
            hint = None
            # D 생성은 공유하며 나머지 네 조건은 고정 순환으로 위치를 교대한다.
            arms = ARMS[1:]
            start = n % len(arms)
            for s in ("D", *arms[start:], *arms[:start]):
                needs_hint = s in ("AD", "BD")
                record = dict(qid=qid)
                if needs_hint and hint is None:
                    record.update(skipped="invalid_D")
                else:
                    prompts = messages(cfg, query, REF, s, hint if needs_hint else None)
                    t = perf_counter()
                    answer, reason, usage = chat(*prompts)
                    ms = round(1000*(perf_counter() - t), 2)
                    record.update(response=answer, input_sha256=digest(prompts), ms=ms,
                                  finish_reason=reason, usage=usage)
                    if reason not in (None, "stop"):
                        record.update(incomplete=True)
                        answer = ""
                    if s == "D":
                        try:
                            hint = decompose(answer)
                        except PlanError:
                            pass
                stages[s].append(record)
                print(dump(dict(stage=s, **record)), file=log, flush=True)
    for s, rows in stages.items():
        save(folder/(s+".jsonl"), rows)
    settings = {**GENERATION, **(extra or {})}
    meta = dict(model=model, generation_hash=digest(settings),
                settings={k:settings[k] for k in GENERATION if type(settings[k]) in (int,float,bool)},
                qids=[q["qid"] for q in qs], queries=digest(qs),
                as_of=REF.isoformat(), prompt_sha256=prompt_hash(), config=digest(cfg),
                calls=sum("response" in r for seq in stages.values() for r in seq),
                hashes={s:file_hash(folder/(s+".jsonl")) for s in STAGES})
    (folder/"COMPLETE.json").write_text(dump(meta), encoding="utf-8")


def replay_arms(folder):
    # 보조 지시를 사용한 soft는 탐색용 묶음 응답에만 존재한다.
    return (*ARMS, "soft") if folder == PROXY else ARMS


def inputs(folder):
    folder = Path(folder).resolve()
    qs = questions()
    if folder == PROXY:
        model = "independent-agent-batches"
    else:
        meta = json.loads((folder/"COMPLETE.json").read_text(encoding="utf-8"))
        qs = qs[:len(meta["qids"])]
        require(qs and meta["qids"] == [q["qid"] for q in qs] and digest(qs) == meta["queries"] and meta["config"] == digest(example_config())
                and meta["as_of"] == REF.isoformat() and meta["prompt_sha256"] == prompt_hash(),
                "실행 설정 또는 프롬프트 불일치")
        model = meta["model"]
    saved = {}
    for s in ("D", *replay_arms(folder)[1:]):
        path = folder/(s+".jsonl")
        if folder != PROXY:
            require(file_hash(path) == meta["hashes"][s], "생성 응답 파일 변경")
        rows = read(path)
        require([r["qid"] for r in rows] == [q["qid"] for q in qs], "응답 누락 또는 순서 변경")
        for r in rows:
            saved[r["qid"],s] = dump(r["output"]) if folder == PROXY else (None if r.get("incomplete") else r.get("response"))
    if folder == PROXY:
        manifest = json.loads((PROXY/"manifest.json").read_text(encoding="utf-8"))
        require(manifest["soft"] == digest(read(PROXY/"soft.jsonl")), "soft 출력 변경")
        require(manifest["prompt"] == prompt_hash() and manifest["questions"] == digest(qs) and manifest["responses"] ==
                {s:digest(read(PROXY/(s+".jsonl"))) for s in STAGES}, "묶음 응답 또는 질문 변경")
    return qs, saved, model


def compile_one(query, arm, text=None, *, concepts=None):
    cfg = dict(example_config(), max_goals=1)
    if concepts is not None:
        cfg["concept_groups"] = concepts
    engine = (DirectEngine if arm in ("A", "AD", "soft") else SearchEngine)(cfg)
    raw = arm == "raw"
    obj = None if raw else parse_response(text)
    require(raw or isinstance(obj, dict), "응답 객체 필요")
    view = engine.preview(query, as_of=REF, user_filters=ACL, mode="bm25", raw=raw, plan=obj)
    # preview는 검색하지 않는다. 생성군에는 생성한 경로만 골라 한 번 실행한다.
    route = "bm25:0" if raw else "bm25:1"
    body = dict(view["requests"][route], size=POOL)
    return body, view["has_unresolved"] or view["verification"] == "pending"


def execute(query, arm, text, invalid_d, search, *, concepts=None):
    if invalid_d and arm in ("AD", "BD"):
        return "invalid_D", [], None, False, "", []
    try:
        body, unresolved = compile_one(query, arm, text, concepts=concepts)
    except (ValueError, TypeError, RecursionError, OverflowError) as e:
        if arm == "raw":
            raise
        return "rejected", [], None, False, str(e)[:200], []
    try:
        result = search(body)
    except ValueError as e:
        if arm == "raw":
            raise
        return "query_error", [], body, unresolved, str(e)[:200], []
    hits = _hits(arm, result)
    ids = [h["_index"]+"/"+h["_id"] for h in hits]
    require(len(set(ids)) == len(ids) <= POOL, "중복 또는 요청량 초과")
    return "ok", ids, body, unresolved, "", [h.get("_score") for h in hits]


def replay(out, search, backend, responses=None, *, concepts=None):
    folder = Path(responses).resolve() if responses else PROXY
    qs, saved, model = inputs(folder)
    arms = replay_arms(folder)
    require(not Path(out).exists(), "기존 출력 경로")
    gold = load_gold(DATA/"gold.jsonl", K)
    require(set(gold) == {q["qid"] for q in questions()}, "정답 ID 불일치")
    rows, trace = [], []
    for q in qs:
        qid = q["qid"]
        group, sets, conflicts = gold[qid]
        invalid_d = False
        try:
            decompose(saved[qid, "D"])
        except PlanError:
            invalid_d = True
        def hit(ids):
            return int(any(s.issubset(ids) for s in sets))
        for arm in arms:
            status, ids, body, unresolved, error, scores = execute(
                q["query"], arm, saved.get((qid,arm)), invalid_d, search, concepts=concepts)
            top = ids[:K]
            # 고정된 10개 후보 안에서 3위 동점 순서에 따른 적중 변동 폭을 구한다.
            outcomes = [hit(top)]
            if len(ids) > K and all(isinstance(x, (float,int)) for x in scores):
                cutoff = scores[K-1]
                ahead = [i for i,score in zip(ids,scores) if score > cutoff]
                tied = [i for i,score in zip(ids,scores) if score == cutoff]
                outcomes = [hit(ahead+list(s)) for s in combinations(tied,K-len(ahead))]
            bad = int(bool(set(top).intersection(conflicts)))
            known = set().union(*sets)
            all_relevant = int(known.issubset(ids))
            pref = None
            if qid == "q06":
                pref = int(all_relevant and ids.index("demo/887026") < ids.index("demo/531722"))
            rows.append(dict(qid=qid, group=group, arm=arm, status=status,
                valid=int(body is not None), executed=int(status=="ok"), unresolved=int(unresolved),
                empty=int(status=="ok" and not ids), pool_hit=hit(ids), hit=hit(top),
                hit_low=min(outcomes), hit_high=max(outcomes),
                all_relevant_in_pool=all_relevant, preference=pref, conflict=bad, clean_hit=hit(top)*(1-bad), n=len(ids), top=" ".join(top)))
            trace.append(dict(qid=qid, arm=arm, status=status, error=error, body=body, candidates=ids, scores=scores))
    summaries = []
    pairs = []
    by_id = {(r["qid"],r["arm"]):r for r in rows}
    for arm in arms:
        sub = [r for r in rows if r["arm"] == arm]
        scores = {k:sum(r[k] for r in sub) for k in
                  ("valid","executed","unresolved","empty","pool_hit","hit","hit_low","hit_high","conflict","clean_hit","all_relevant_in_pool")}
        summaries.append(dict(arm=arm, questions=len(qs), **scores, preference=next((r["preference"] for r in sub if r["qid"]=="q06"),None)))
    for left,right in [("raw",s) for s in arms[1:]]+[("A","B"),("AD","BD"),("A","AD"),("B","BD")] + ([("A","soft")] if "soft" in arms else []):
        for q in qs:
            qid=q["qid"]
            a,b=by_id[qid,left],by_id[qid,right]
            pairs.append(dict(qid=qid, base=left, trial=right,
                              **{k:b[k]-a[k] for k in ("valid","pool_hit","hit","conflict","clean_hit")}))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    save_csv(out/"summary.csv", summaries)
    save_csv(out/"by_query.csv", rows)
    save_csv(out/"pairs.csv", pairs)
    save(out/"trace.jsonl", trace)
    provenance = dict(backend=backend, model=model, as_of=REF.isoformat(), pool=POOL, k=K,
                      qids=[q["qid"] for q in qs], prompts=prompt_hash(),
                      inputs={s:digest(read(folder/(s+".jsonl"))) for s in ("D", *arms[1:])},
                      data={s:digest(read(DATA/(s+".jsonl"))) for s in ("questions","corpus","gold")})
    if concepts is not None:
        provenance["concept_groups_sha256"] = digest(concepts)
    (out/"COMPLETE.json").write_text(dump(provenance), encoding="utf-8")
    for row in summaries:
        print(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--generate", type=Path, metavar="CONFIG", help="실제 chat 모델을 호출한다")
    source.add_argument("--responses", type=Path, help="기존 모델 응답 폴더")
    p.add_argument("--limit", type=int, choices=range(1,11))
    p.add_argument("--concepts", type=Path, help="검색 재생 시 적용할 개념별 표기 그룹 JSON")
    args = p.parse_args()
    if args.out.exists() or (args.limit and not args.generate):
        p.error("새 출력 경로 필요. --limit은 --generate에서만 사용")
    concepts = load_concepts(args.concepts) if args.concepts else None
    responses = args.responses
    if args.generate:
        cfg = load_config(args.generate)
        if concepts is None:
            concepts = cfg.get("concept_groups")
        responses = args.out/"responses"
        generate(responses, TrialChat(cfg).sample, cfg["endpoints"]["chat"]["model"], args.limit or 3,
                 cfg["endpoints"]["chat"].get("extra"))
    replay(args.out/"score", MiniIndex(read(DATA/"corpus.jsonl")).search, "MiniIndex", responses, concepts=concepts)


if __name__ == "__main__":
    main()
