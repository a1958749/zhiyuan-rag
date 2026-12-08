"""Retrieval operations exposed as tools: hybrid search, exact identifier lookup, evidence reads."""

from __future__ import annotations

import re
import time

from .index import CorpusIndex

LEG_CAP = 50
RRF_K = 60
PREVIEW_CHARS = 400


def rrf(legs: list[list[str]], k: int, rrf_k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion with deterministic id tie-breaks."""
    scores: dict[str, float] = {}
    for leg in legs:
        for rank, doc_id in enumerate(dict.fromkeys(leg), 1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda r: (-r[1], r[0]))[:k]


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


class Searcher:
    def __init__(self, index: CorpusIndex, embedder):
        if index.provenance != embedder.provenance:
            raise ValueError("query embedder does not match the index provenance")
        self.index, self.embedder = index, embedder

    def _row(self, doc_id: str, score: float, preview: str | None = None) -> dict:
        meta = self.index.metadata.get(doc_id, {})
        return {"doc_id": doc_id, "source": meta.get("url") or meta.get("source") or "",
                "score": round(score, 6),
                "preview": preview if preview is not None else _clean(self.index.texts[doc_id])[:PREVIEW_CHARS]}

    def hybrid_search(self, query: str, k: int = 10) -> dict:
        """Dense + BM25 (ordinary tokens) fused by RRF — the "H0" configuration."""
        started = time.perf_counter()
        k = max(1, min(int(k), LEG_CAP))
        vector = self.embedder.encode([query], is_query=True)[0]
        dense = [doc_id for doc_id, _ in self.index.dense_search(vector, LEG_CAP)]
        lexical = [doc_id for doc_id, _ in self.index.ordinary.search(query, LEG_CAP)]
        fused = rrf([dense, lexical], k)
        return {"query": query, "results": [self._row(doc_id, score) for doc_id, score in fused],
                "elapsed_seconds": round(time.perf_counter() - started, 3)}

    def dense_search(self, query: str, k: int = 10) -> dict:
        """Dense (embedding) search only — the retrieval of DocsGPT's native ClassicRAG ("B0")."""
        started = time.perf_counter()
        k = max(1, min(int(k), LEG_CAP))
        vector = self.embedder.encode([query], is_query=True)[0]
        hits = self.index.dense_search(vector, k)
        return {"query": query, "results": [self._row(doc_id, float(score)) for doc_id, score in hits],
                "elapsed_seconds": round(time.perf_counter() - started, 3)}

    def exact_lookup(self, identifier: str, k: int = 10) -> dict:
        """Documents containing ``identifier`` as a whole token (case-sensitive).

        Ranked by occurrence count, then by shorter document (denser mention), then id.
        Preview is a window around the first occurrence.
        """
        started = time.perf_counter()
        identifier = identifier.strip()
        k = max(1, min(int(k), LEG_CAP))
        if not identifier:
            return {"identifier": identifier, "results": [], "total_matches": 0}
        pattern = re.compile(r"(?<![\w.])" + re.escape(identifier) + r"(?![\w])")
        matches = []
        for doc_id, text in self.index.texts.items():
            if identifier not in text:  # fast C-level prefilter
                continue
            found = list(pattern.finditer(text))
            if found:
                matches.append((doc_id, len(found), len(text), found[0].start()))
        matches.sort(key=lambda m: (-m[1], m[2], m[0]))
        rows = []
        for doc_id, count, _, position in matches[:k]:
            text = self.index.texts[doc_id]
            window = _clean(text[max(0, position - 160): position + 240])
            rows.append(self._row(doc_id, float(count), preview=window))
        return {"identifier": identifier, "results": rows, "total_matches": len(matches),
                "elapsed_seconds": round(time.perf_counter() - started, 3)}

    def read_evidence(self, doc_id: str, offset: int = 0, max_chars: int = 6000) -> dict:
        if doc_id not in self.index.texts:
            raise KeyError(f"unknown doc_id: {doc_id}")
        text = self.index.texts[doc_id]
        offset = max(0, int(offset))
        max_chars = max(200, min(int(max_chars), 20000))
        chunk = text[offset: offset + max_chars]
        end = offset + len(chunk)
        meta = self.index.metadata.get(doc_id, {})
        return {"doc_id": doc_id, "source": meta.get("url") or meta.get("source") or "", "text": chunk,
                "offset": offset, "total_chars": len(text), "next_offset": end if end < len(text) else None}
