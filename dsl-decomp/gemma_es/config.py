"""연결 정보와 LLM에 보여줄 논리 필드를 분리한다."""
import json
import math
import re
from pathlib import Path

from .concepts import concept_index

ROOT = Path(__file__).resolve().parent.parent
FIELD = re.compile(r"[\w-]+(?:\.[\w-]+)*")


def _require(test, message):
    if not test:
        raise ValueError(message)


def _positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def validate_filters(filters):
    _require(isinstance(filters, list) and all(
        isinstance(f, dict) and len(f) == 1 for f in filters
    ), "서버가 만든 ES filter 객체의 리스트가 필요합니다.")


def validate_config(cfg):
    _require(isinstance(cfg, dict), "설정이 JSON 객체여야 합니다.")
    needed = {"index", "text_fields", "source_fields", "fields", "vector_field",
              "vector_dims", "base_filters", "require_user_filters", "top_k",
              "window", "num_candidates", "rrf_k", "weights", "query_prefix"}
    _require(needed <= cfg.keys(), "누락 설정 " + ", ".join(sorted(needed - cfg.keys())))
    _require(isinstance(cfg["index"], str) and re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", cfg["index"]),
             "index에는 단일 인덱스 또는 별칭을 넣으세요.")
    _require(isinstance(cfg["text_fields"], dict) and cfg["text_fields"]
             and all(_positive(x) for x in cfg["text_fields"].values()), "text_fields 형식 오류")
    _require(isinstance(cfg["source_fields"], list) and cfg["source_fields"], "source_fields가 비었습니다.")
    _require(isinstance(cfg["fields"], dict), "fields는 객체여야 합니다.")
    paths = [*cfg["text_fields"], *cfg["source_fields"], cfg["vector_field"]]
    for name, spec in cfg["fields"].items():
        _require(re.fullmatch(r"[a-z][a-z0-9_]{0,39}", name) and isinstance(spec, dict)
                 and spec.get("type") in ("keyword", "date")
                 and type(spec.get("prefilter")) is bool
                 and isinstance(spec.get("description"), str) and spec["description"].strip(),
                 f"논리 필드 {name} 설정 오류")
        paths.append(spec.get("path"))
        if "pattern" in spec:
            try:
                re.compile(spec["pattern"])
            except (TypeError, re.error) as exc:
                raise ValueError(f"논리 필드 {name}의 pattern 오류") from exc
    _require(all(isinstance(p, str) and FIELD.fullmatch(p) for p in paths),
             "필드 경로를 확인하세요. 와일드카드나 스크립트는 지원하지 않습니다.")
    _require(not any(cfg["vector_field"] == p or cfg["vector_field"].startswith(p + ".")
                     for p in cfg["source_fields"]), "벡터 필드는 source_fields에서 제외하세요.")
    _require(all(type(cfg[k]) is int for k in ("vector_dims", "top_k", "window", "num_candidates", "rrf_k"))
             and 0 < cfg["vector_dims"] <= 4096 and cfg["rrf_k"] >= 0
             and 1 <= cfg["top_k"] <= cfg["window"] < cfg["num_candidates"] <= 10000,
             "차원, rrf_k 및 1 ≤ top_k ≤ window < num_candidates ≤ 10000 설정을 확인하세요.")
    _require(isinstance(cfg["weights"], dict) and all(_positive(cfg["weights"].get(k))
             for k in ("bm25", "dense")), "두 검색 방식의 가중치는 양수여야 합니다.")
    _require(type(cfg["require_user_filters"]) is bool
             and isinstance(cfg["query_prefix"], str), "권한 설정 또는 prefix 형식 오류")
    for key, default, high in (("max_goals", 3, 3), ("search_timeout_ms", 5000, 120000)):
        x = cfg.get(key, default)
        _require(type(x) is int and 1 <= x <= high, f"{key} 범위 오류 (1~{high})")
    _require(len(cfg["text_fields"]) <= 16, "본문 필드는 최대 16개입니다.")
    validate_filters(cfg["base_filters"])
    concept_index(cfg.get("concept_groups", []))


def load_concepts(path):
    groups = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    concept_index(groups)
    return groups


def load_config(path="config.json"):
    cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    validate_config(cfg)
    return cfg
