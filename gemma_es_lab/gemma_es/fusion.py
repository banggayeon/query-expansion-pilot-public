"""여러 BM25 질의와 벡터 질의의 순위를 검색 방식별로 합쳐 후보를 정렬한다."""

import math
import re


def _hits(route: str, response: dict) -> list[dict]:
    """사용자 정의 검색 어댑터도 부분 실패를 빈 결과로 넘기지 않도록 검사한다."""
    error = f"{route} 검색이 불완전하거나 응답 형식이 잘못되었습니다."
    if not isinstance(response, dict) or response.get("error") is not None:
        raise RuntimeError(error)
    if (response.get("timed_out", False) is not False
            or response.get("terminated_early", False) is not False):
        raise RuntimeError(error)
    if "_shards" in response:
        shards = response["_shards"]
        if (not isinstance(shards, dict) or type(shards.get("failed")) is not int
                or shards["failed"] != 0 or shards.get("failures")):
            raise RuntimeError(error)
    container = response.get("hits")
    if not isinstance(container, dict) or not isinstance(container.get("hits"), list):
        raise RuntimeError(error)
    for hit in container["hits"]:
        if (not isinstance(hit, dict) or not isinstance(hit.get("_source"), dict)
                or not all(isinstance(hit.get(k), str) and hit[k] for k in ("_index", "_id"))):
            raise RuntimeError(error)
    return container["hits"]


def fuse(cfg: dict, responses: dict[str, dict]) -> list[dict]:
    """질의마다 1위부터 매기고 각 검색 방식의 최고 순위만 가중 RRF에 반영한다.

    같은 문서를 여러 검색어가 찾더라도 BM25 기여도는 한 번만 더한다.
    원문의 벡터 검색과 재작성한 벡터 검색도 같은 규칙으로 처리한다.
    """
    limit, k, weights = cfg.get("top_k"), cfg.get("rrf_k"), cfg.get("weights")
    if type(limit) is not int or limit <= 0 or type(k) is not int or k < 0:
        raise ValueError("top_k는 양의 정수, rrf_k는 0 이상의 정수여야 합니다.")
    for family in ("bm25", "dense"):
        weight = weights.get(family) if isinstance(weights, dict) else None
        if type(weight) not in (int, float) or not 0 < weight < math.inf:
            raise ValueError(f"weights.{family}에는 유한한 양수가 필요합니다.")
    if not isinstance(responses, dict) or not responses or not all(
        isinstance(r, str) and re.fullmatch(r"(?:bm25|dense):[0-9]+", r) for r in responses
    ):
        raise ValueError("응답에 bm25:0 또는 dense:0 같은 검색 경로가 필요합니다.")

    docs: dict[tuple[str, str], dict] = {}
    # 먼저 끝난 검색에 따라 문서 내용이나 동점 순서가 바뀌지 않도록 순서를 고정한다.
    for route in sorted(responses):
        for rank, hit in enumerate(_hits(route, responses[route]), start=1):
            key = (hit["_index"], hit["_id"])
            if key not in docs:
                docs[key] = {
                    "_index": key[0], "_id": key[1], "_source": hit["_source"], "ranks": {}
                }
            docs[key]["ranks"].setdefault(route, rank)

    for doc in docs.values():
        best = {}
        for route, rank in doc["ranks"].items():
            family = route.split(":", 1)[0]
            best[family] = min(rank, best.get(family, rank))
        doc["rrf_score"] = sum(weights[f] / (k + rank) for f, rank in best.items())

    return sorted(docs.values(), key=lambda d: (
        -d["rrf_score"], min(d["ranks"].values()), d["_index"], d["_id"]
    ))[:limit]
