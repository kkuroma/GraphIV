"""
Query and document vectors, from the endpoint the corpus was encoded with

Documents carry a prompt prefix, so a query missing its own lands elsewhere in the space
A document is cut to the window with the server's own tokenizer, so the host must be llama-server
"""

from __future__ import annotations

import json
import math
import threading
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

from src.core.llm import headers

TIMEOUT = 180
# the window loses the two special tokens the server adds
SPECIAL_TOKENS = 2
# no text this short can overflow the window, so it skips the tokenizer
SAFE_CHARS = 400
MAX_CHARS = 4000
FITTERS = 8
# seconds an embedder has to answer a probe or an unload before it counts as down
PROBE_TIMEOUT = 2


@dataclass(frozen=True)
class EmbeddingEndpoint:
    """
    The embedding server and everything a request to it needs, from `[endpoints]`
    """

    url: str
    name: str
    key: str = ""
    query_prefix: str = ""
    document_prefix: str = ""
    max_seq: int = 512
    fallback: str = ""
    unload: str = ""

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> EmbeddingEndpoint:
        """
        Reads the endpoint from a parsed config

        Args:
            config: The parsed config.toml.

        Returns:
            The endpoint.
        """
        ep = config["endpoints"]
        return cls(
            url=str(ep["EMBEDDING_ENDPOINT"]).rstrip("/"),
            name=str(ep["EMBEDDING_NAME"]),
            key=str(ep["EMBEDDING_API_KEY"]),
            query_prefix=str(ep["EMBEDDING_QUERY_PREFIX"]),
            document_prefix=str(ep["EMBEDDING_DOCUMENT_PREFIX"]),
            max_seq=int(ep["EMBEDDING_MAX_SEQ"]),
            fallback=str(ep.get("EMBEDDING_FALLBACK", "")).rstrip("/"),
            unload=str(ep.get("EMBEDDING_UNLOAD", "")),
        )


def live(endpoint: EmbeddingEndpoint) -> EmbeddingEndpoint:
    """
    The endpoint when it answers a probe, else its fallback

    Args:
        endpoint: The embedding server.

    Returns:
        The endpoint, or a copy pointing at the fallback.
    """
    if not endpoint.fallback:
        return endpoint
    probe = urllib.request.Request(f"{endpoint.url}/v1/models", headers=headers(endpoint.key))
    try:
        with urllib.request.urlopen(probe, timeout=PROBE_TIMEOUT):
            return endpoint
    except OSError:
        return replace(endpoint, url=endpoint.fallback)


def release(endpoint: EmbeddingEndpoint) -> None:
    """
    Unloads the embedder through its server's unload route, leaving it be when the route fails

    Args:
        endpoint: The embedding server.
    """
    try:
        _ = post(
            replace(endpoint, url=endpoint.unload), "", {"model": endpoint.name}, PROBE_TIMEOUT
        )
    except (OSError, ValueError):
        return


class Holds:
    """
    The calls using the embedder in this process, probing it once and unloading it when none is left
    """

    def __init__(self) -> None:
        """
        Starts with no call holding the embedder
        """
        self.count = 0
        self.lock = threading.Lock()
        self.chosen: dict[EmbeddingEndpoint, EmbeddingEndpoint] = {}

    def route(self, endpoint: EmbeddingEndpoint) -> EmbeddingEndpoint:
        """
        The endpoint or its fallback, probed once while any call holds the embedder

        Args:
            endpoint: The embedding server.

        Returns:
            The endpoint to send to.
        """
        with self.lock:
            if endpoint in self.chosen:
                return self.chosen[endpoint]
        picked = live(endpoint)
        with self.lock:
            if self.count:
                self.chosen[endpoint] = picked
        return picked

    @contextmanager
    def held(self, endpoint: EmbeddingEndpoint) -> Iterator[None]:
        """
        Holds the embedder for one call, unloading it when the last call ends

        Args:
            endpoint: The embedding server, unloaded only when it names an unload route.
        """
        with self.lock:
            self.count += 1
        try:
            yield
        finally:
            with self.lock:
                self.count -= 1
                idle = self.count == 0
                if idle:
                    self.chosen.clear()
            if idle and endpoint.unload:
                release(endpoint)


HOLDS = Holds()


def embed(endpoint: EmbeddingEndpoint, text: str) -> list[float]:
    """
    One query vector, unit normalized

    Args:
        endpoint: The embedding server.
        text: The question.

    Returns:
        The vector.
    """
    endpoint = HOLDS.route(endpoint)
    body = {"model": endpoint.name, "input": [f"{endpoint.query_prefix}{text}"]}
    raw = post(endpoint, "/v1/embeddings", body)["data"][0]["embedding"]
    return unit([float(x) for x in raw])


def unit(raw: list[float]) -> list[float]:
    """
    One vector scaled to length one

    Args:
        raw: The vector.

    Returns:
        The unit normalized vector.
    """
    norm = math.sqrt(sum(x * x for x in raw)) or 1.0
    return [x / norm for x in raw]


def post(
    endpoint: EmbeddingEndpoint, route: str, payload: dict[str, Any], timeout: float = TIMEOUT
) -> Any:
    """
    One json request to the embedding server

    Args:
        endpoint: The embedding server.
        route: The path under its url.
        payload: The request body.
        timeout: Seconds before the request is given up.

    Returns:
        The decoded reply.
    """
    request = urllib.request.Request(
        f"{endpoint.url}{route}", json.dumps(payload).encode(), headers(endpoint.key)
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def fit(endpoint: EmbeddingEndpoint, text: str) -> str:
    """
    Cuts one document to the model's window using the server's own tokenizer

    Args:
        endpoint: The embedding server.
        text: The prefixed document.

    Returns:
        The document, shortened only when it overflows.
    """
    if len(text) <= SAFE_CHARS:
        return text
    window = endpoint.max_seq - SPECIAL_TOKENS
    tokens = post(endpoint, "/tokenize", {"content": text, "add_special": False})["tokens"]
    if len(tokens) <= window:
        return text
    keep = window
    while True:
        cut = str(post(endpoint, "/detokenize", {"tokens": tokens[:keep]})["content"])
        # detokenized text can tokenize longer than the tokens it came from
        again = post(endpoint, "/tokenize", {"content": cut, "add_special": False})["tokens"]
        if len(again) <= window:
            return cut
        keep -= 1


def embed_documents(endpoint: EmbeddingEndpoint, texts: list[str]) -> list[list[float]]:
    """
    Many document vectors in one call, each prefixed and cut to the window first

    Args:
        endpoint: The embedding server.
        texts: The documents, without their prefix.

    Returns:
        One unit vector per document, in order.
    """
    if not texts:
        return []
    endpoint = HOLDS.route(endpoint)
    with ThreadPoolExecutor(max_workers=FITTERS) as pool:
        held = list(
            pool.map(lambda t: fit(endpoint, endpoint.document_prefix + t[:MAX_CHARS]), texts)
        )
    rows = post(endpoint, "/v1/embeddings", {"model": endpoint.name, "input": held})["data"]
    return [
        unit([float(x) for x in r["embedding"]]) for r in sorted(rows, key=lambda r: r["index"])
    ]
