"""Context engineering: token accounting, tool-result shaping and history compaction.

Two mechanisms keep the prompt bounded:

1. **Shaping** (at insertion time): a tool result larger than ``tool_result_max_tokens`` is
   shortened. Structured search results keep every ``doc_id`` and only lose preview text,
   so the model can still ask for the full document with ``read_evidence``.
2. **Compaction** (before each model call): when the prompt exceeds a threshold, older
   tool results are replaced by a one-line stub listing their doc_ids ("observation
   masking"), or — with ``compaction="summarize"`` — by an LLM-written summary.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

from .evidence import extract_doc_ids


@lru_cache(maxsize=1)
def _encoder():
    try:
        import tiktoken
        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # offline / missing BPE file: fall back to a char heuristic
        return None


def count_tokens(text: str) -> int:
    """Proxy token count (cl100k_base). Not the provider's exact tokenizer."""
    encoder = _encoder()
    if encoder is None:
        return max(1, len(text) // 4)
    return len(encoder.encode(text, disallowed_special=()))


def message_tokens(messages: list[dict]) -> int:
    total = 0
    for message in messages:
        total += 4 + count_tokens(str(message.get("content") or ""))
        for call in message.get("tool_calls") or []:
            total += count_tokens(json.dumps(call, ensure_ascii=False))
    return total


def truncate_text(text: str, max_tokens: int, note: str = "") -> tuple[str, bool]:
    if count_tokens(text) <= max_tokens:
        return text, False
    low, high = 0, len(text)
    while low < high:  # binary search the longest prefix that fits
        mid = (low + high + 1) // 2
        if count_tokens(text[:mid]) <= max_tokens:
            low = mid
        else:
            high = mid - 1
    return text[:low] + f"\n...[truncated{': ' + note if note else ''}]", True


def shape_tool_result(text: str, max_tokens: int) -> tuple[str, bool]:
    """Fit a tool result into ``max_tokens`` while preserving document identities."""
    if count_tokens(text) <= max_tokens:
        return text, False
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return truncate_text(text, max_tokens, "result too long")
    rows = data.get("results") if isinstance(data, dict) else None
    if isinstance(rows, list) and rows:
        for limit in (400, 240, 120, 60, 0):
            for row in rows:
                if isinstance(row, dict) and isinstance(row.get("preview"), str):
                    row["preview"] = row["preview"][:limit] + ("…" if len(row["preview"]) > limit else "")
            candidate = json.dumps(data, ensure_ascii=False)
            if count_tokens(candidate) <= max_tokens:
                return candidate + "\n[previews shortened; use read_evidence(doc_id) for full text]", True
        return truncate_text(json.dumps(data, ensure_ascii=False), max_tokens, "result too long")
    if isinstance(data, dict) and isinstance(data.get("text"), str):
        shown, _ = truncate_text(data["text"], max(50, max_tokens - 120))
        data["text"] = shown
        data["note"] = "text truncated; call read_evidence again with a larger offset to continue"
        return json.dumps(data, ensure_ascii=False), True
    return truncate_text(text, max_tokens, "result too long")


@dataclass
class CompactionEvent:
    strategy: str
    before_tokens: int
    after_tokens: int
    masked_messages: int


class ContextManager:
    def __init__(self, budget_tokens: int = 24000, keep_recent: int = 2, strategy: str = "mask",
                 enabled: bool = True, threshold: float = 0.75,
                 summarizer: Callable[[str], str] | None = None):
        if strategy not in ("mask", "summarize", "off"):
            raise ValueError("compaction strategy must be mask|summarize|off")
        self.budget, self.keep_recent = budget_tokens, keep_recent
        self.strategy, self.enabled, self.threshold = strategy, enabled, threshold
        self.summarizer = summarizer
        self._summaries: dict[str, str] = {}

    def prepare(self, messages: list[dict]) -> tuple[list[dict], CompactionEvent | None]:
        """Return the messages to send. The canonical history is never mutated."""
        before = message_tokens(messages)
        if not self.enabled or self.strategy == "off" or before <= self.budget * self.threshold:
            return messages, None
        tool_positions = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
        maskable = tool_positions[:-self.keep_recent] if self.keep_recent else tool_positions
        prepared = [dict(m) for m in messages]
        masked = 0
        for position in maskable:
            content = str(prepared[position].get("content") or "")
            if content.startswith("[compacted"):
                continue
            ids = _ids_in_text(content)
            if self.strategy == "summarize" and self.summarizer:
                key = prepared[position].get("tool_call_id", str(position))
                if key not in self._summaries:
                    self._summaries[key] = self.summarizer(content)
                stub = f"[compacted summary] {self._summaries[key]} (doc_ids: {', '.join(ids) or 'none'})"
            else:
                stub = (f"[compacted earlier result; doc_ids: {', '.join(ids) or 'none'}. "
                        f"Call read_evidence(doc_id) to view a document again.]")
            prepared[position]["content"] = stub
            masked += 1
            if message_tokens(prepared) <= self.budget * self.threshold:
                break
        return prepared, CompactionEvent(self.strategy, before, message_tokens(prepared), masked)


def _ids_in_text(content: str) -> list[str]:
    start, end = content.find("{"), content.rfind("}")
    if start != -1 and end > start:
        try:
            return extract_doc_ids(json.loads(content[start:end + 1]))
        except json.JSONDecodeError:
            pass
    return []
