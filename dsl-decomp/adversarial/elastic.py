"""Elasticsearch 8.15.x 전용. 로컬 임시 인덱스와 고정 계획을 사용한다."""
from datetime import date
import http.client
import json
import uuid
import re

from gemma_es.config import ROOT, load_config
from gemma_es.demo import ACL
from gemma_es.mapping import check_mapping
from run_pilot import run_arm


def cases():
    out = []

    def add(query, good, bad, scope, hypothesis, risk, *, rank=None, mode="bm25",
            allowed="필수 조건을 모두 보존하는 동등한 검색 또는 후검증", analyze=None):
        docs = {"G": good, "X": bad}
        for key, data in docs.items():
            if isinstance(data, str):
                docs[key] = {"body": data}
        if mode == "hybrid":
            docs["G"]["embedding"] = [0.0, 1.0, 0.0]
            docs["X"]["embedding"] = [1.0, 0.0, 0.0]
        goal = dict(need=query, scope=scope, rank=rank or {}, verify=[])
        out.append(dict(id=f"E{len(out)+1:02}", group="실제 ES " + mode, tier="B",
                        query=query, docs=docs, sets=[["G"]], conflicts=["X"],
                        expected="조건에 맞는 G를 회수하고 X는 제외", allowed=allowed,
                        hypothesis=hypothesis, risk=risk, mode=mode, analyze=analyze,
                        plan=dict(goals=[goal], unresolved=[])))

    def both(*words):
        return {"must": [{"match": w} for w in words]}

    for word, good, bad in [
        ("베어링", "베어링을 교체함", "부싱 교체함"),
        ("윤활", "윤활 작업", "도장 작업"),
        ("냉각수", "냉각수누출 발생", "오일누출 발생"),
        ("PLC", "plc 리셋", "PC 리셋"),
    ]:
        add(f"{word} 관련 기록", good, bad, {"match": word},
            f"‘{word}’ 토큰이 조사·붙여쓰기·대소문자 변형에도 남는지 검사",
            "표면형 분절", analyze=good)
    for token, bad in [("EQ-17", "EQ-18 누설"), ("PT-101", "PT 101 누설")]:
        add(f"본문에 코드 {token} 그대로 포함", token + " 누설", bad,
            {"field": "body", "match": token} if token.startswith("EQ") else
            {"field": "body", "match_phrase": token},
            "기본 OR의 접두어 공유 또는 구두점 소실이 코드 충돌을 만든다",
            "코드 토큰 충돌", analyze=token)
    eq = dict(field="equipment", op="eq", value="EQ-17")
    add("설비 EQ-17 기록", dict(equipment_id="EQ-17", body="누설"),
        dict(equipment_id="EQ-18", body="누설"), eq,
        "keyword로 관리하면 공통 접두어에도 정확히 구별한다", "코드 토큰 충돌")
    for slop in (2, 1, 0):
        add("본문에 실패 성공 순서로, 중간 단어 최대 하나", "실패 이후 성공", "성공 실패",
            dict(field="body", match_phrase="실패 성공", slop=slop),
            f"slop={slop}에서 한 칸 간격과 역순을 구분하는가", "구문 거리와 순서",
            allowed="순서 보장 근접 검색 또는 명시적 순서 판정")
    split = dict(title="펌프", body="맥동")
    for scope in [dict(match="펌프 맥동", operator="and"), both("펌프", "맥동")]:
        add("제목과 본문 통틀어 펌프 맥동 두 단어 필수", split, {"title":"펌프","body":"진동"},
            scope, "한 필드 AND와 독립 필수 절의 분산 일치 차이", "필드 분산")
    for n in (1, 2):
        add("발열 진동 누유 중 두 가지 이상 언급", "발열 진동", "누유",
            dict(should=[{"match": w} for w in ("발열", "진동", "누유")], minimum_should_match=n),
            f"최소 {n}절 설정이 단일 증상을 허용하는지 검사", "최소 일치 수")
    for kind in ("match", "match_phrase"):
        add("누설 기록 중 점검 예정 문구는 제외", "누설 점검 완료", "누설 점검 예정",
            dict(must=[{"match":"누설"}], must_not=[{kind:"점검 예정"}]),
            f"{kind} 제외가 점검 완료까지 지우는가", "제외 범위")
    for hard in (False, True):
        add("설비 EQ-17 본문에 반드시 균열 포함", dict(equipment_id="EQ-17", body="균열"),
            dict(equipment_id="EQ-17", body="마모"),
            dict(filter=[eq], must=[{"field":"body", "match":"균열"}]) if hard else eq,
            "마모 벡터가 더 가까울 때 균열 필수 조건의 경로 간 보존",
            "rank 전용 제약", rank={"field":"body", "match":"균열"}, mode="hybrid")
    for n, source in enumerate([0, 2, 4, 5], 1):
        c = dict(out[source], tier="C", id=f"N{n:02}", group="Nori", analyzer="nori")
        c["hypothesis"] = "Nori 적용 시 " + c["hypothesis"]
        out.append(c)
    return out


class Local:
    def __init__(self, port):
        self.port = port
        self.version = self.request("GET", "/")["version"]["number"]
        if not self.version.startswith("8.15."):
            raise ValueError(self.version)

    def request(self, verb, path, data=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            body = None if data is None else json.dumps(data, ensure_ascii=False).encode()
            conn.request(verb, path, body, {"Content-Type": "application/json"})
            resp = conn.getresponse()
            result = json.loads(resp.read())
            if resp.status >= 300:
                raise RuntimeError(result)
            return result
        finally:
            conn.close()

    def run(self, c):
        cfg = load_config(ROOT / "config.example.json")
        cfg.update(index="qa-dsl-" + uuid.uuid4().hex, vector_dims=3)
        path = "/" + cfg["index"]
        analyzer = c.get("analyzer", "standard")
        props = {f: dict(type="text", analyzer=analyzer) for f in ("title", "body")}
        props.update(tenant=dict(type="keyword"), equipment_id=dict(type="keyword"), written_at=dict(type="date"),
                     embedding=dict(type="dense_vector", dims=3, index=True, similarity="cosine"))
        self.request("PUT", path, dict(settings=dict(number_of_shards=1, number_of_replicas=0),
                                        mappings=dict(properties=props)))
        try:
            errors = check_mapping(cfg, self.request("GET", path + "/_mapping"))
            if errors:
                raise ValueError(errors)
            for key, doc in c["docs"].items():
                if not re.fullmatch("[A-Z0-9]+", key):
                    raise ValueError(key)
                self.request("PUT", path + "/_doc/" + key, doc)
            self.request("POST", path + "/_refresh")
            tokens = []
            if c.get("analyze"):
                response = self.request("POST", path + "/_analyze",
                                        dict(field="body", text=c["analyze"]))
                tokens = [t["token"] for t in response["tokens"]]
            return self.compare(cfg, path, c, tokens)
        finally:
            self.request("DELETE", path)

    def compare(self, cfg, path, c, tokens):
        mode = c.get("mode", "hybrid" if "goal_vectors" in c else "bm25")
        pool, k = c.get("pool", 12), c.get("k", 2)
        acl = ACL if "goal_vectors" in c else None
        vectors = {c["query"]: c.get("raw_vector", [1.0, 0.0, 0.0])}
        for g, v in zip(c["plan"]["goals"], c.get("goal_vectors", [])):
            vectors[g["need"]] = v

        local = self

        class Adapter:
            def __init__(self, fixed):
                self.fixed = fixed
                self.routes = {}

            def chat(self, system, user):
                return json.dumps(self.fixed)

            def search(self, body):
                result = local.request("POST", path + "/_search", body)
                # 한 목적에 한해 어휘/벡터 경로별 실제 반환 순서 기록.
                if c.get("mechanism") == "경로별 슬롯 분할":
                    dense = "knn" in body
                    query = body["knn"] if dense else body["query"]["bool"]
                    filters = query["filter"]["bool"]["filter"] if dense else query["filter"]
                    key = ("dense:" if dense else "bm25:") + ("0" if filters == acl else "1")
                    self.routes[key] = [h["_id"] for h in result["hits"]["hits"]]
                return result

            def embed(self, text):
                return vectors[text]

        def arm(name, fixed=None):
            client = Adapter(fixed)
            (row,), trace = run_arm(cfg, client, c["id"], c["query"], date(2026, 12, 15),
                                    name, mode=mode, pool=pool, k=k, user_filters=acl)
            if trace["issues"] or trace["plan_failure"]:
                raise RuntimeError(trace)
            trace["routes"] = dict(sorted(client.routes.items()))
            return [x.split("/")[1] for x in row["ranked"]], trace

        raw, base = arm("raw")
        hits, trace = arm("planned", c["plan"])
        ok = any(set(s) <= set(hits) for s in c["sets"]) and not set(c["conflicts"]) & set(hits)
        note = f'ES {self.version} {c.get("analyzer","standard")} 원문 {raw} → 계획 {hits}'
        if trace["routes"]:
            note += f' 원문 실행 {base["routes"]} 계획 실행 {trace["routes"]}'
        if c.get("swap_ids"):
            a, b = c["swap_ids"]
            swapped = dict(c, docs={b: c["docs"][a], a: c["docs"][b]}, swap_ids=None)
            swapped_result = self.run(swapped)
            original = {a: b, b: a}[swapped_result["hits"][0]]
            note += f" ID 교환 후 기존 {original} 문서가 1위"
        if c.get("reference"):
            control, _ = arm("planned", c["reference"])
            note += f" 대조 계획 {control}"
        if tokens:
            note += f" 분석 {tokens}"
        note += f' 경로 건수 {trace["returned"]}'
        return dict(status="PASS" if ok else "FAIL", k=k, raw=raw, hits=hits,
                    cause="조건 보존" if ok else (c.get("risk") or c.get("cause") or c["mechanism"]), observed=note)
