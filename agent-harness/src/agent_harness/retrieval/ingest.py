"""Build a searchable knowledge base from a folder of your own files.

    harness ingest <folder> --out indexes/<name> [--embedder http|hash]

Files are split into overlapping character chunks. Each chunk becomes one document with the same id
scheme as the FreshStack corpus, ``<name>/<relative path>_<start>_<end>``, so citations, the evidence
ledger, ``read_evidence`` and the web UI work unchanged. The result is a normal ``CorpusIndex``
(dense vectors + two BM25 indexes) written to its own folder; existing indexes are never touched.
"""

from __future__ import annotations

import html
import json
import re
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable

from .embedder import HashEmbedder, HttpEmbedder
from .index import CorpusIndex

TEXT_SUFFIXES = {".md", ".mdx", ".txt", ".rst", ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".go", ".rs",
                 ".c", ".cpp", ".h", ".cs", ".rb", ".php", ".sh", ".ps1", ".sql", ".json", ".yaml", ".yml",
                 ".toml", ".ini", ".cfg", ".csv", ".ipynb"}
HTML_SUFFIXES = {".html", ".htm"}
PDF_SUFFIXES = {".pdf"}
SKIP_DIRS = {".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__", ".mypy_cache",
             ".pytest_cache", "dist", "build", ".idea", ".vscode"}
MAX_FILE_BYTES = 5 * 1024 * 1024
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | HTML_SUFFIXES | PDF_SUFFIXES


class _TextOnly(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "pre", "tr"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def _html_text(raw: str) -> str:
    parser = _TextOnly()
    parser.feed(raw)
    return re.sub(r"\n{3,}", "\n\n", html.unescape("".join(parser.parts))).strip()


def _notebook_text(raw: str) -> str:
    cells = json.loads(raw).get("cells", [])
    return "\n\n".join("".join(c.get("source", [])) for c in cells if c.get("cell_type") in ("markdown", "code"))


def read_file_text(path: Path) -> str | None:
    """Plain text of a supported file, or None when it cannot be read (reason is skipped silently)."""
    suffix = path.suffix.lower()
    if suffix in PDF_SUFFIXES:
        try:
            from pypdf import PdfReader
        except ImportError:
            return None
        return "\n\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)
    raw = path.read_bytes().decode("utf-8", errors="replace")
    if suffix in HTML_SUFFIXES:
        return _html_text(raw)
    if suffix == ".ipynb":
        try:
            return _notebook_text(raw)
        except (ValueError, AttributeError):
            return raw
    return raw


def chunk_text(text: str, chunk_chars: int = 2400, overlap: int = 200) -> list[tuple[int, int]]:
    """(start, end) character spans covering ``text``. Breaks prefer a blank line, then a newline,
    in the last 30% of a window, so chunks rarely cut a paragraph or function in half."""
    if chunk_chars <= overlap:
        raise ValueError("chunk_chars must be larger than overlap")
    spans, start, n = [], 0, len(text)
    while start < n:
        end = min(start + chunk_chars, n)
        if end < n:
            floor = start + int(chunk_chars * 0.7)
            for sep in ("\n\n", "\n"):
                cut = text.rfind(sep, floor, end)
                if cut != -1:
                    end = cut + len(sep)
                    break
        spans.append((start, end))
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return spans


def _safe_id_part(relative: str) -> str:
    # citations are written as [doc:<id>]: an id may not contain whitespace or "]"
    return re.sub(r"[\s\]\[]+", "_", relative)


def collect_documents(folder: str | Path, name: str, chunk_chars: int = 2400, overlap: int = 200,
                      on_skip: Callable[[str, str], None] | None = None) -> tuple[list[dict], list[str]]:
    """Walk ``folder`` and return (documents, files used)."""
    root = Path(folder).resolve()
    if not root.is_dir():
        raise ValueError(f"not a folder: {folder}")
    documents, files = [], []
    for path in sorted(root.rglob("*")):
        parts = path.relative_to(root).parts
        # hidden files and folders (.env, .git, .secrets.json ...) and tool folders are never indexed
        if not path.is_file() or any(p.startswith(".") for p in parts) or any(p in SKIP_DIRS for p in parts[:-1]):
            continue
        relative = path.relative_to(root).as_posix()
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if path.stat().st_size > MAX_FILE_BYTES:
            on_skip and on_skip(relative, "larger than 5 MB")
            continue
        try:
            text = read_file_text(path)
        except Exception as exc:  # one broken file must not stop the whole build
            on_skip and on_skip(relative, f"unreadable: {exc}")
            continue
        if text is None:
            on_skip and on_skip(relative, "PDF support needs the optional 'pypdf' package")
            continue
        if not text.strip():
            on_skip and on_skip(relative, "no text")
            continue
        files.append(relative)
        stem = f"{name}/{_safe_id_part(relative)}"
        for start, end in chunk_text(text, chunk_chars, overlap):
            chunk = text[start:end]
            if chunk.strip():
                documents.append({"doc_id": f"{stem}_{start}_{end}", "text": chunk,
                                  "metadata": {"source": relative, "knowledge_base": name}})
    return documents, files


def http_embedder(url: str, timeout: float = 180.0) -> HttpEmbedder:
    """An HttpEmbedder whose expected provenance is whatever the running service reports."""
    import httpx

    response = httpx.post(url.rstrip("/") + "/v1/embeddings", json={"input": ["probe"], "is_query": False},
                          timeout=timeout)
    response.raise_for_status()
    return HttpEmbedder(url, response.json()["provenance"], timeout=timeout)


def ingest_folder(folder: str | Path, out: str | Path, embedder, name: str | None = None,
                  chunk_chars: int = 2400, overlap: int = 200,
                  log: Callable[[str], None] = lambda message: None) -> dict:
    """Build an index from ``folder`` into ``out`` (a new or empty folder). Returns a summary."""
    out = Path(out)
    if out.exists() and any(out.iterdir()) and not (out / "kb.json").is_file():
        raise ValueError(f"{out} exists and is not a knowledge base built by ingest; choose another --out")
    name = name or out.name
    if not re.fullmatch(r"[\w.-]+", name):
        raise ValueError("knowledge base name may only contain letters, digits, '.', '_' and '-'")
    started = time.perf_counter()
    skipped: list[dict] = []
    documents, files = collect_documents(folder, name, chunk_chars, overlap,
                                         on_skip=lambda f, why: skipped.append({"file": f, "reason": why}))
    if not documents:
        raise ValueError(f"no readable files in {folder} (supported: {', '.join(sorted(SUPPORTED_SUFFIXES))})")
    log(f"{len(files)} files -> {len(documents)} chunks; embedding with {embedder.provenance.get('model')}")
    CorpusIndex.build(documents, out, embedder)
    summary = {"name": name, "source_folder": str(Path(folder).resolve()), "files": len(files),
               "chunks": len(documents), "skipped": skipped, "chunk_chars": chunk_chars, "overlap": overlap,
               "embedder": embedder.provenance, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
               "seconds": round(time.perf_counter() - started, 1)}
    (out / "kb.json").write_text(json.dumps({**summary, "file_list": files}, indent=1, ensure_ascii=False),
                                 encoding="utf-8")
    return summary


def make_embedder(kind: str, url: str = "http://127.0.0.1:8093", dimension: int = 256):
    if kind == "hash":
        return HashEmbedder(dimension)
    if kind == "http":
        embedder = http_embedder(url)
        embedder.check()
        return embedder
    raise ValueError(f"unknown embedder {kind!r}")
