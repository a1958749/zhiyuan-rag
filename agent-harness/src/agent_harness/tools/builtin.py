"""Built-in workspace tools. Every path is resolved and confined to the workspace root."""

from __future__ import annotations

import re
from pathlib import Path

from .base import Tool, ToolOutput

_MAX_FILE_BYTES = 2_000_000
_SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache"}


class Workspace:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()

    def resolve(self, relative: str) -> Path:
        candidate = (self.root / relative).resolve()
        if candidate != self.root and not candidate.is_relative_to(self.root):
            raise PermissionError(f"path escapes workspace: {relative}")
        return candidate

    def list_dir(self, args: dict) -> ToolOutput:
        target = self.resolve(args.get("path", "."))
        if not target.is_dir():
            return ToolOutput(f"Error: not a directory: {args.get('path', '.')}", is_error=True)
        entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        lines = [f"{p.name}/" if p.is_dir() else f"{p.name}  ({p.stat().st_size} bytes)"
                 for p in entries if p.name not in _SKIP_DIRS][:200]
        return ToolOutput("\n".join(lines) or "(empty)")

    def read_file(self, args: dict) -> ToolOutput:
        target = self.resolve(args["path"])
        if not target.is_file():
            return ToolOutput(f"Error: no such file: {args['path']}", is_error=True)
        if target.stat().st_size > _MAX_FILE_BYTES:
            return ToolOutput("Error: file too large", is_error=True)
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, int(args.get("start_line", 1)))
        count = int(args.get("max_lines", 200))
        chunk = lines[start - 1:start - 1 + count]
        body = "\n".join(f"{start + i:>5}  {line}" for i, line in enumerate(chunk))
        more = f"\n... ({len(lines) - (start - 1 + len(chunk))} more lines)" if start - 1 + len(chunk) < len(lines) else ""
        doc_id = "file:" + target.relative_to(self.root).as_posix()
        return ToolOutput(f"[doc_id: {doc_id}]\n" + body + more, data={"doc_id": doc_id})

    def grep(self, args: dict) -> ToolOutput:
        try:
            pattern = re.compile(args["pattern"])
        except re.error as exc:
            return ToolOutput(f"Error: invalid regex: {exc}", is_error=True)
        base = self.resolve(args.get("path", "."))
        limit = int(args.get("max_results", 50))
        hits: list[str] = []
        files_hit: list[dict] = []
        files = [base] if base.is_file() else (p for p in base.rglob("*") if p.is_file())
        for file in files:
            if any(part in _SKIP_DIRS for part in file.parts) or file.stat().st_size > _MAX_FILE_BYTES:
                continue
            try:
                text = file.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for number, line in enumerate(text.splitlines(), 1):
                if pattern.search(line):
                    relative = file.relative_to(self.root).as_posix()
                    hits.append(f"{relative}:{number}: {line.strip()[:200]}")
                    files_hit.append({"doc_id": "file:" + relative, "line": number})
                    if len(hits) >= limit:
                        return ToolOutput("\n".join(hits) + f"\n... (stopped at {limit} matches)",
                                          data={"results": files_hit})
        return ToolOutput("\n".join(hits) or "(no matches)", data={"results": files_hit})

    def write_file(self, args: dict) -> ToolOutput:
        target = self.resolve(args["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(args["content"], encoding="utf-8")
        return ToolOutput(f"wrote {len(args['content'])} characters to {args['path']}")


def workspace_tools(root: str | Path, include_write: bool = False) -> list[Tool]:
    ws = Workspace(root)
    path_prop = {"type": "string", "description": "Path relative to the workspace root."}
    tools = [
        Tool("list_dir", "List files and folders in a workspace directory.",
             {"type": "object", "properties": {"path": path_prop}, "additionalProperties": False},
             ws.list_dir),
        Tool("read_file", "Read a text file from the workspace, with line numbers.",
             {"type": "object", "properties": {
                 "path": path_prop,
                 "start_line": {"type": "integer", "minimum": 1},
                 "max_lines": {"type": "integer", "minimum": 1, "maximum": 1000}},
              "required": ["path"], "additionalProperties": False},
             ws.read_file),
        Tool("grep", "Search workspace files with a regular expression; returns path:line: text.",
             {"type": "object", "properties": {
                 "pattern": {"type": "string", "minLength": 1},
                 "path": path_prop,
                 "max_results": {"type": "integer", "minimum": 1, "maximum": 500}},
              "required": ["pattern"], "additionalProperties": False},
             ws.grep),
    ]
    if include_write:
        tools.append(Tool("write_file", "Create or overwrite a text file in the workspace.",
                          {"type": "object", "properties": {"path": path_prop, "content": {"type": "string"}},
                           "required": ["path", "content"], "additionalProperties": False},
                          ws.write_file, risk="write"))
    return tools
