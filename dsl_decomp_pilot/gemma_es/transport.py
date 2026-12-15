"""Gemma, 임베딩 서버, Elasticsearch에 직접 연결하는 동기 HTTP 클라이언트."""

import http.client
import json
import math
import os
import re
import ssl
from urllib.parse import urlsplit

_MAX_BYTES = 32 * 1024 * 1024


class AccessDenied(RuntimeError):
    """서비스 인증·권한 실패 시 부분 결과도 반환하지 않는다."""


class Clients:
    """각 서비스를 호출할 때만 해당 환경변수와 설정을 읽는다."""

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def _endpoint(self, name: str) -> dict:
        endpoints = self.cfg.get("endpoints")
        ep = endpoints.get(name) if isinstance(endpoints, dict) else None
        if not isinstance(ep, dict) or not ep.get("url_env"):
            raise RuntimeError(f"endpoints.{name}.url_env 설정이 필요합니다.")
        for key in ("url_env", "auth_env", "ca_env"):
            if key in ep and (not isinstance(ep[key], str)
                              or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", ep[key])):
                raise RuntimeError(f"endpoints.{name}.{key} 환경변수 이름 형식 오류")
        return ep

    def _request(self, name: str, suffix: str = "", body: dict | None = None) -> dict:
        ep = self._endpoint(name)
        url = os.getenv(ep["url_env"])
        if not url:
            raise RuntimeError(f"{ep['url_env']} 환경변수에 {name} URL을 지정하세요.")

        # http.client는 프록시 환경변수 및 리다이렉트를 자동으로 따르지 않는다.
        # 예외에 URL, 인증 헤더, 검색 내용, 서버의 오류 본문을 노출하지 않는다.
        conn = None
        try:
            parts = urlsplit(url)
            if (parts.scheme not in ("https", "http") or not parts.hostname
                    or parts.username is not None or parts.fragment
                    or (name == "es" and parts.query) or parts.port == 0
                    or any(ch.isspace() or ord(ch) < 32 for ch in url)):
                raise RuntimeError(f"{name} URL 형식 오류. 인증 정보는 헤더로 설정하세요.")
            path = parts.path.rstrip("/") + suffix if suffix else (parts.path or "/")
            if parts.query:
                path += "?" + parts.query
            timeout = float(self.cfg.get("timeout_seconds", 30))
            if not math.isfinite(timeout) or timeout <= 0:
                raise RuntimeError("timeout_seconds는 양수여야 합니다.")
            if parts.scheme == "https":
                ca = os.getenv(ep["ca_env"]) if ep.get("ca_env") else None
                context = ssl.create_default_context(cafile=ca or None)
                conn = http.client.HTTPSConnection(parts.hostname, parts.port,
                                                    timeout=timeout, context=context)
            else:
                conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout)
            headers = {"Accept": "application/json"}
            auth = os.getenv(ep["auth_env"]) if ep.get("auth_env") else None
            if auth:
                if "\r" in auth or "\n" in auth:
                    raise RuntimeError(f"{name} 인증 헤더 형식 오류")
                headers["Authorization"] = auth
            data = None
            if body is not None:
                headers["Content-Type"] = "application/json"
                data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
            conn.request("POST" if body is not None else "GET", path, data, headers)
            with conn.getresponse() as response:
                if response.status in (401, 403):
                    raise AccessDenied(f"{name} 접근 거부 (HTTP {response.status})")
                if not 200 <= response.status < 300:
                    raise RuntimeError(f"{name} 요청 실패 (HTTP {response.status})")
                raw = response.read(_MAX_BYTES + 1)
                if len(raw) > _MAX_BYTES:
                    raise RuntimeError(f"{name} 응답이 32 MiB를 초과했습니다.")
            result = json.loads(raw.decode("utf-8"))
        except (OSError, http.client.HTTPException, ValueError, TypeError,
                OverflowError, RecursionError):
            raise RuntimeError(f"{name} 연결 또는 JSON 처리 실패. URL, TLS, 타임아웃을 확인하세요.") from None
        finally:
            if conn is not None:
                conn.close()

        if not isinstance(result, dict) or result.get("error") is not None:
            raise RuntimeError(f"{name} 오류 또는 잘못된 JSON 응답")
        return result

    def _model_request(self, name: str, payload: dict) -> dict:
        ep = self._endpoint(name)
        model, extra = ep.get("model"), ep.get("extra", {})
        if not isinstance(model, str) or not model.strip():
            raise RuntimeError(f"endpoints.{name}.model 설정이 필요합니다.")
        if not isinstance(extra, dict) or {"messages", "model", "stream", "input"} & extra.keys():
            raise RuntimeError(f"endpoints.{name}.extra 형식 오류 또는 예약된 키 사용")
        return self._request(name, body={**payload, **extra, "model": model})

    def chat(self, system: str, user: str) -> str:
        response = self._model_request("chat", {
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0, "max_tokens": 1800, "stream": False,
        })
        choices = response.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            first = choices[0]
            if first.get("finish_reason") not in ("stop", None):
                raise RuntimeError("chat 응답이 정상 종료되지 않았습니다. 토큰 한도 등을 확인하세요.")
            message = first.get("message")
            text = message.get("content") if isinstance(message, dict) else None
            if isinstance(text, str) and text.strip():
                return text
        raise RuntimeError("chat 응답의 choices[0].message.content 형식 오류")

    def embed(self, text: str) -> list[float]:
        data = self._model_request("embedding", {"input": text}).get("data")
        if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
            raise RuntimeError("embedding 응답의 data 형식 오류")
        vec, dims = data[0].get("embedding"), self.cfg.get("vector_dims")
        if type(dims) is not int or dims <= 0 or not isinstance(vec, list) or len(vec) != dims:
            raise RuntimeError("임베딩 차원이 vector_dims와 일치하지 않습니다.")
        try:
            if all(type(x) in (int, float) and math.isfinite(x) for x in vec) and any(vec):
                return [float(x) for x in vec]
        except OverflowError:
            pass
        raise RuntimeError("임베딩에 잘못된 값이 있거나 영벡터입니다.")

    def _index(self) -> str:
        index = self.cfg.get("index")
        if not isinstance(index, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", index):
            raise RuntimeError("index에는 인덱스 이름 또는 별칭 하나만 지정하세요.")
        return index

    def search(self, body: dict) -> dict:
        if not isinstance(body, dict):
            raise RuntimeError("검색 요청은 JSON 객체여야 합니다.")
        result = self._request("es", f"/{self._index()}/_search", body)
        shards, hits = result.get("_shards"), result.get("hits")
        if (result.get("timed_out") is not False or result.get("terminated_early")
                or not isinstance(shards, dict) or type(shards.get("failed")) is not int
                or shards["failed"] != 0 or shards.get("failures")
                or not isinstance(hits, dict) or not isinstance(hits.get("hits"), list)
                or not all(isinstance(hit, dict) for hit in hits["hits"])):
            raise RuntimeError("Elasticsearch 부분 검색 또는 응답 형식 오류")
        return result

    def mapping(self) -> dict:
        result = self._request("es", f"/{self._index()}/_mapping")
        if not result or not all(isinstance(v, dict) and isinstance(v.get("mappings"), dict)
                                 for v in result.values()):
            raise RuntimeError("Elasticsearch 매핑 응답 형식 오류")
        return result

    def version(self) -> dict:
        result = self._request("es", "/")
        version = result.get("version")
        if not isinstance(version, dict) or not isinstance(version.get("number"), str):
            raise RuntimeError("Elasticsearch 버전 응답 형식 오류")
        return result
