"""Evidence ledger and citation validation.

The harness — not the model — keeps track of which documents were actually shown during
a run. A final answer may only cite those. This turns "don't hallucinate sources" from
a prompt request into an enforced invariant.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

CITATION = re.compile(r"\[doc:([^\]\s]+)\]")
ABSTAIN_MARKER = "[INSUFFICIENT_EVIDENCE]"


def extract_doc_ids(data: Any) -> list[str]:
    """Collect ``doc_id`` values from any nested tool payload, in order of appearance."""
    found: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            doc_id = node.get("doc_id")
            if isinstance(doc_id, str) and doc_id:
                found.append(doc_id)
            for value in node.values():
                if isinstance(value, (dict, list)):
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(data)
    return list(dict.fromkeys(found))


@dataclass
class Validation:
    ok: bool
    abstained: bool
    cited: list[str]
    unknown: list[str]
    reason: str


@dataclass
class EvidenceLedger:
    seen: dict[str, dict] = field(default_factory=dict)   # doc_id -> first sighting info
    order: list[str] = field(default_factory=list)        # first-seen order (ranked evidence list)

    def add(self, doc_ids: list[str], tool: str, step: int, full_text: bool = False) -> None:
        for doc_id in doc_ids:
            if doc_id not in self.seen:
                self.seen[doc_id] = {"tool": tool, "step": step, "full_text": full_text}
                self.order.append(doc_id)
            elif full_text:
                self.seen[doc_id]["full_text"] = True

    def validate(self, answer: str, require_citations: bool = True) -> Validation:
        cited = list(dict.fromkeys(CITATION.findall(answer)))
        abstained = ABSTAIN_MARKER in answer
        unknown = [doc_id for doc_id in cited if doc_id not in self.seen]
        if not answer.strip():
            return Validation(False, False, cited, unknown, "empty answer")
        if unknown:
            return Validation(False, abstained, cited, unknown,
                              f"cited documents that were never retrieved in this run: {unknown}")
        if not cited and not abstained and require_citations:
            return Validation(False, False, cited, unknown,
                              "no citations; cite evidence as [doc:<id>] or declare " + ABSTAIN_MARKER)
        return Validation(True, abstained and not cited, cited, unknown, "ok")
