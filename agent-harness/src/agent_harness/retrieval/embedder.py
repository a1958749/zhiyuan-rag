"""Query embedders. The index records the embedder's provenance; a mismatch fails loudly."""

from __future__ import annotations

import hashlib
import re

import numpy as np


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("embeddings must be a finite 2-D array")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("zero embedding vector")
    return np.ascontiguousarray(vectors / norms, dtype=np.float32)


class HttpEmbedder:
    """Client for the local GPU embedding service (Qwen3-Embedding-0.6B, port 8093)."""

    def __init__(self, url: str, expected_provenance: dict, timeout: float = 180.0):
        self.url = url.rstrip("/")
        self.provenance = expected_provenance
        self.dimension = int(expected_provenance.get("dimension", 1024))
        self.timeout = timeout

    def check(self) -> None:
        import httpx

        try:
            httpx.get(self.url + "/health", timeout=5).raise_for_status()
        except Exception as exc:
            raise RuntimeError(f"embedding service at {self.url} is not reachable: {exc}") from exc

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        import httpx

        response = httpx.post(self.url + "/v1/embeddings", json={"input": texts, "is_query": is_query},
                              timeout=self.timeout)
        response.raise_for_status()
        body = response.json()
        if body.get("provenance") != self.provenance:
            raise ValueError("embedding service provenance does not match the index")
        rows = body["data"]
        if [row["index"] for row in rows] != list(range(len(texts))):
            raise ValueError("embedding rows out of order")
        return normalize_rows(np.asarray([row["embedding"] for row in rows]))


class HashEmbedder:
    """Deterministic feature-hashing embedder for tests and CPU-only demos. Not semantic SOTA."""

    def __init__(self, dimension: int = 256):
        self.dimension = dimension
        self.provenance = {"model": "hash-embedder-v1", "dimension": dimension}

    def check(self) -> None:
        return None

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = re.findall(r"\w+", text.lower())
            for a, b in zip(tokens, tokens[1:] + [""]):
                for feature in (a, a + " " + b):
                    digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
                    index = int.from_bytes(digest[:4], "little") % self.dimension
                    out[row, index] += 1.0 if digest[4] & 1 else -1.0
            if not out[row].any():
                out[row, 0] = 1.0
        return normalize_rows(out)
