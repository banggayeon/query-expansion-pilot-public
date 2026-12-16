"""검색을 실행하기 전에 ES 8.15의 GET /{index}/_mapping 응답을 검사한다."""


def _resolve(root: dict, path: str, *, alias: bool = True) -> dict:
    node = root
    rest = path
    while rest:
        # object의 하위 필드는 properties, 다중 필드(예: name.raw)는 fields에 있다.
        children = node.get("properties") or node.get("fields") or {}
        if not isinstance(children, dict):
            raise ValueError("잘못된 필드 매핑")
        if rest in children:  # subobjects=false에서 점을 포함한 필드명
            name, rest = rest, ""
        else:
            name, _, rest = rest.partition(".")
        node = children.get(name)
        if not isinstance(node, dict):
            raise ValueError("매핑에서 필드를 찾을 수 없음")
        if node.get("type") == "nested":
            raise ValueError("nested 전용 쿼리가 필요한 필드")
        if node.get("enabled") is False:
            raise ValueError("enabled=false인 객체")
    if node.get("type") == "alias":
        target = node.get("path")
        if not alias or not isinstance(target, str) or not target:
            raise ValueError("잘못된 필드 별칭")
        return _resolve(root, target, alias=False)
    return node


_TYPES = {
    "text": {"text", "match_only_text"},
    "keyword": {"keyword", "constant_keyword"},
    "date": {"date", "date_nanos"},
    "dense_vector": {"dense_vector"},
}


def _check_field(node: dict, expected: str, cfg: dict) -> None:
    actual = node.get("type")
    if actual not in _TYPES[expected]:
        raise ValueError(f"{expected} 필요, 현재 {actual or 'object'}")
    if node.get("index") is False:
        # 날짜와 키워드는 doc_values만으로도 필터링할 수 있다.
        if expected not in {"date", "keyword"} or node.get("doc_values") is False:
            raise ValueError("index=false로 검색 불가")
    if actual == "text" and node.get("index_options") in {"docs", "freqs"}:
        raise ValueError("match_phrase에 필요한 위치 정보가 없음")
    if expected == "dense_vector":
        if node.get("element_type", "float") != "float":
            raise ValueError("실수 임베딩용 element_type=float 필요")
        if node.get("dims") != cfg["vector_dims"]:
            raise ValueError(f"vector_dims={cfg['vector_dims']}, 매핑 dims={node.get('dims')}")


def check_mapping(cfg: dict, mapping: dict, *, dense: bool = True) -> list[str]:
    """별칭이 가리키는 모든 인덱스를 확인한다. 설정은 이미 검증되었다고 가정한다.

    _source에는 동적 매핑이 꺼진 원문 등도 들어갈 수 있으므로 source_fields의
    실제 반환 여부는 별도로 샘플 검색에서 확인해야 한다.
    """
    if not isinstance(mapping, dict) or not mapping:
        return ["비어 있거나 잘못된 _mapping 응답"]
    checks = [(path, "text") for path in cfg["text_fields"]]
    checks.extend((f["path"], f["type"]) for f in cfg["fields"].values())
    if dense:
        checks.append((cfg["vector_field"], "dense_vector"))
    errors = []
    for index, data in mapping.items():
        root = data.get("mappings") if isinstance(data, dict) else None
        if not isinstance(root, dict) or not isinstance(root.get("properties"), dict):
            errors.append(f"{index} | mappings.properties 없음")
            continue
        source = root.get("_source", {})
        if not isinstance(source, dict) or source.get("enabled") is False:
            errors.append(f"{index} | _source를 읽을 수 없음")
        for path, expected in checks:
            try:
                _check_field(_resolve(root, path), expected, cfg)
            except ValueError as exc:
                errors.append(f"{index} | {path} | {exc}")
    return errors
