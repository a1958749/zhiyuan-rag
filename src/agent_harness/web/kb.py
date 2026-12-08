"""Knowledge bases for the web UI: the built-in corpus plus your own uploaded files.

Layout of a user knowledge base (everything stays on this machine)::

    kb/<name>/files/            uploaded files (flat, sanitized names)
    kb/<name>/index-<stamp>/    one built index per build; a new build never touches a live index
    kb/<name>/current.json      {"index": "index-<stamp>"} -> the index in use

Building runs in a background thread with ``ingest_folder``; the UI polls ``status``.
"""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..retrieval.ingest import SUPPORTED_SUFFIXES, ingest_folder, make_embedder

DEFAULT_KB = "freshstack-langchain"
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,39}")
MAX_FILES, MAX_FILE_BYTES, MAX_TOTAL_BYTES = 100, 5 * 1024 * 1024, 40 * 1024 * 1024


class UploadError(ValueError):
    pass


@dataclass
class KnowledgeBase:
    name: str
    label: str
    index_path: str
    embedder: str          # "http" or "hash": what the retrieval server must use for this index
    builtin: bool = False
    files: int = 0
    chunks: int = 0


def safe_filename(filename: str) -> str:
    """The base name of an uploaded file, or UploadError. Never a path."""
    name = Path(str(filename).replace("\\", "/")).name.strip()
    if not name or name.startswith(".") or name in ("..",):
        raise UploadError(f"invalid file name {filename!r}")
    if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
        raise UploadError(f"{name}: unsupported file type (supported: {', '.join(sorted(SUPPORTED_SUFFIXES))})")
    return re.sub(r'[<>:"|?*\x00-\x1f]', "_", name)


class KnowledgeBases:
    def __init__(self, default_index: str, root: str | Path = "kb", embedder_url: str = "http://127.0.0.1:8093",
                 default_embedder: str = "http", embedder_kind: str = "auto",
                 make: Callable[[str, str], object] = make_embedder):
        self.default_index, self.default_embedder = default_index, default_embedder
        self.root = Path(root)
        self.embedder_url, self.embedder_kind = embedder_url, embedder_kind
        self._make = make
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ listing
    def _user_kb(self, folder: Path) -> KnowledgeBase | None:
        pointer = folder / "current.json"
        if not pointer.is_file():
            return None
        index = folder / json.loads(pointer.read_text(encoding="utf-8"))["index"]
        meta_path = index / "kb.json"
        if not meta_path.is_file():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        embedder = "hash" if str(meta.get("embedder", {}).get("model", "")).startswith("hash") else "http"
        return KnowledgeBase(folder.name, folder.name, str(index), embedder, False,
                             meta.get("files", 0), meta.get("chunks", 0))

    def list(self) -> list[KnowledgeBase]:
        bases = [KnowledgeBase(DEFAULT_KB, "FreshStack LangChain（评测语料）", self.default_index,
                               self.default_embedder, True)]
        if self.root.is_dir():
            for folder in sorted(p for p in self.root.iterdir() if p.is_dir()):
                kb = self._user_kb(folder)
                if kb:
                    bases.append(kb)
        return bases

    def get(self, name: str) -> KnowledgeBase:
        for kb in self.list():
            if kb.name == name:
                return kb
        raise LookupError(f"unknown knowledge base {name!r}")

    # ------------------------------------------------------------------ uploads
    def _check_name(self, name: str) -> str:
        if not NAME_RE.fullmatch(name or "") or name == DEFAULT_KB:
            raise UploadError("knowledge base name: 1-40 letters, digits, '.', '_' or '-', starting with a letter "
                              "or digit")
        return name

    def save_uploads(self, name: str, files: list[tuple[str, bytes]]) -> list[str]:
        name = self._check_name(name)
        if not files:
            raise UploadError("no files")
        if len(files) > MAX_FILES:
            raise UploadError(f"at most {MAX_FILES} files per upload")
        cleaned = []
        for filename, data in files:
            safe = safe_filename(filename)
            if len(data) > MAX_FILE_BYTES:
                raise UploadError(f"{safe}: larger than {MAX_FILE_BYTES // (1024 * 1024)} MB")
            cleaned.append((safe, data))
        if sum(len(d) for _, d in cleaned) > MAX_TOTAL_BYTES:
            raise UploadError(f"upload larger than {MAX_TOTAL_BYTES // (1024 * 1024)} MB in total")
        target = self.root / name / "files"
        target.mkdir(parents=True, exist_ok=True)
        for safe, data in cleaned:
            path = (target / safe).resolve()
            if target.resolve() not in path.parents:   # belt and braces: safe_filename already strips paths
                raise UploadError(f"invalid file name {safe!r}")
            path.write_bytes(data)
        return [s for s, _ in cleaned]

    # ------------------------------------------------------------------ building
    def _embedder(self):
        if self.embedder_kind != "auto":
            return self._make(self.embedder_kind, self.embedder_url)
        try:
            return self._make("http", self.embedder_url)
        except Exception:  # no GPU service: still usable, with the lexical-heavy hash embedder
            return self._make("hash", self.embedder_url)

    def status(self, name: str) -> dict:
        with self._lock:
            job = dict(self._jobs.get(name, {}))
        files = self.root / name / "files"
        job.setdefault("state", "idle")
        job["uploaded"] = sorted(p.name for p in files.iterdir()) if files.is_dir() else []
        return job

    def build(self, name: str, background: bool = True) -> dict:
        name = self._check_name(name)
        source = self.root / name / "files"
        if not source.is_dir() or not any(source.iterdir()):
            raise UploadError("upload some files first")
        with self._lock:
            if self._jobs.get(name, {}).get("state") == "building":
                raise UploadError("already building")
            self._jobs[name] = {"state": "building", "started": time.time(), "message": "建立索引中…"}
        if background:
            threading.Thread(target=self._build, args=(name, source), daemon=True, name=f"kb-{name}").start()
        else:
            self._build(name, source)
        return self.status(name)

    def _build(self, name: str, source: Path) -> None:
        folder = self.root / name
        index = folder / f"index-{time.strftime('%Y%m%d-%H%M%S')}-{int(time.time() * 1000) % 1000:03d}"
        try:
            summary = ingest_folder(source, index, self._embedder(), name=name)
            (folder / "current.json").write_text(json.dumps({"index": index.name}), encoding="utf-8")
            job = {"state": "ready", "files": summary["files"], "chunks": summary["chunks"],
                   "skipped": summary["skipped"], "seconds": summary["seconds"],
                   "embedder": summary["embedder"].get("model"), "message": "可以提问了"}
        except Exception as exc:
            shutil.rmtree(index, ignore_errors=True)
            job = {"state": "error", "message": str(exc)}
        with self._lock:
            self._jobs[name] = job

    def prune(self, name: str, in_use: set[str] = frozenset()) -> list[str]:
        """Delete builds that are neither current nor in use. Call it only after the session has
        switched away from an old build: a retrieval server keeps its index files open."""
        folder = self.root / name
        pointer = folder / "current.json"
        if name == DEFAULT_KB or not pointer.is_file():
            return []
        keep = {json.loads(pointer.read_text(encoding="utf-8"))["index"]} | {Path(p).name for p in in_use}
        removed = []
        for old in folder.glob("index-*"):
            if old.name not in keep:
                shutil.rmtree(old, ignore_errors=True)
                removed.append(old.name)
        return removed
