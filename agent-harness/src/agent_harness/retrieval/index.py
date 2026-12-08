"""Corpus index: exact dense vectors (FAISS inner product) + two BM25 indexes.

On-disk layout (compatible with indexes built by my earlier DevSupport experiments):

    manifest.json   schema, count, dimension, embedder provenance, file hashes, lexical_paths
    ids.json        ordered doc ids
    corpus.json     [{doc_id, text, metadata}]
    vectors.npy     float32 unit vectors, one row per id
    ordinary/       BM25S index, lowercase word tokens
    identifier/     BM25S index, code-aware tokens
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .tokenize import identifier_tokens, ordinary_tokens

BM25_PARAMETERS = {"k1": 1.5, "b": 0.75, "method": "lucene", "backend": "numpy"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _log(message: str) -> None:
    print(f"[retrieval] {message}", file=sys.stderr, flush=True)  # stdout belongs to MCP


class LexicalIndex:
    def __init__(self, ids: list[str], identifier: bool = False, engine=None):
        self.ids, self.identifier, self.engine = ids, identifier, engine

    @property
    def tokenizer(self):
        return identifier_tokens if self.identifier else ordinary_tokens

    def build(self, texts: list[str]) -> "LexicalIndex":
        import bm25s

        tokens = [self.tokenizer(text) for text in texts]
        if not any(tokens):
            tokens = [[""] for _ in tokens]
        self.engine = bm25s.BM25(**BM25_PARAMETERS)
        self.engine.index(tokens, show_progress=False)
        return self

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        tokens = self.tokenizer(query, is_query=True)
        if not tokens:
            return []
        scores = np.asarray(self.engine.get_scores(tokens))
        top = np.argsort(-scores)[: max(k * 4, k)]
        rows = [(self.ids[i], float(scores[i])) for i in top if scores[i] > 0]
        return sorted(rows, key=lambda r: (-r[1], r[0]))[:k]

    def save(self, path: Path) -> None:
        self.engine.save(str(path), allow_pickle=False)

    @classmethod
    def load(cls, path: Path, ids: list[str], identifier: bool = False) -> "LexicalIndex":
        import bm25s

        engine = bm25s.BM25.load(str(path), allow_pickle=False, load_corpus=False)
        if engine.scores["num_docs"] != len(ids):
            raise ValueError(f"lexical index {path.name} count mismatch")
        return cls(ids, identifier, engine)


@dataclass
class CorpusIndex:
    ids: list[str]
    texts: dict[str, str]
    metadata: dict[str, dict]
    vectors: np.ndarray
    dense: object
    ordinary: LexicalIndex
    identifier: LexicalIndex
    manifest: dict

    @property
    def provenance(self) -> dict:
        return self.manifest["provenance"]

    def dense_search(self, query_vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        query = np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32)
        depth = min(len(self.ids), max(k * 4, 200))
        scores, positions = self.dense.search(query, depth)
        rows = [(self.ids[int(p)], float(s)) for p, s in zip(positions[0], scores[0]) if p >= 0]
        return sorted(rows, key=lambda r: (-r[1], r[0]))[:k]

    # -- persistence ---------------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path, verify: bool = False) -> "CorpusIndex":
        import faiss

        root = Path(path)
        started = time.perf_counter()
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("schema") != 1:
            raise ValueError("unsupported index schema")
        if verify:
            for name, digest in manifest["files"].items():
                if _sha256(root / name) != digest:
                    raise ValueError(f"index file hash mismatch: {name}")
            _log("integrity verified")
        ids = json.loads((root / "ids.json").read_text(encoding="utf-8"))
        rows = json.loads((root / "corpus.json").read_text(encoding="utf-8"))
        if [r["doc_id"] for r in rows] != ids:
            raise ValueError("corpus.json and ids.json disagree")
        vectors = np.load(root / "vectors.npy", allow_pickle=False).astype(np.float32, copy=False)
        if vectors.shape != (len(ids), manifest["dimension"]):
            raise ValueError("vector shape mismatch")
        dense = faiss.IndexFlatIP(manifest["dimension"])
        dense.add(np.ascontiguousarray(vectors))
        lexical = manifest.get("lexical_paths", {"ordinary": "ordinary", "identifier": "identifier"})
        index = cls(ids=ids, texts={r["doc_id"]: r["text"] for r in rows},
                    metadata={r["doc_id"]: r.get("metadata") or {} for r in rows}, vectors=vectors, dense=dense,
                    ordinary=LexicalIndex.load(root / lexical["ordinary"], ids),
                    identifier=LexicalIndex.load(root / lexical["identifier"], ids, identifier=True),
                    manifest=manifest)
        _log(f"loaded {len(ids)} documents in {time.perf_counter() - started:.1f}s")
        return index

    @classmethod
    def build(cls, documents: list[dict], path: str | Path, embedder, batch_size: int = 64) -> "CorpusIndex":
        """Build an index from ``[{doc_id, text, metadata}]`` with any embedder."""
        root = Path(path)
        root.mkdir(parents=True, exist_ok=True)
        ids = [d["doc_id"] for d in documents]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate doc_id")
        texts = [d["text"] for d in documents]
        chunks = [embedder.encode(texts[i:i + batch_size]) for i in range(0, len(texts), batch_size)]
        vectors = np.concatenate(chunks).astype(np.float32)
        np.save(root / "vectors.npy", vectors, allow_pickle=False)
        (root / "ids.json").write_text(json.dumps(ids, ensure_ascii=False), encoding="utf-8")
        rows = [{"doc_id": d["doc_id"], "text": d["text"], "metadata": d.get("metadata") or {}} for d in documents]
        (root / "corpus.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        LexicalIndex(ids).build(texts).save(root / "ordinary")
        LexicalIndex(ids, identifier=True).build(texts).save(root / "identifier")
        files = ["vectors.npy", "ids.json", "corpus.json"] + [
            f"{d}/{p.name}" for d in ("ordinary", "identifier") for p in (root / d).iterdir() if p.is_file()]
        manifest = {"schema": 1, "count": len(ids), "dimension": int(vectors.shape[1]),
                    "provenance": embedder.provenance, "bm25": BM25_PARAMETERS, "contextual": False,
                    "files": {name: _sha256(root / name) for name in files}}
        (root / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        return cls.load(root)
