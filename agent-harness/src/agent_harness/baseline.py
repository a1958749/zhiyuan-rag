"""R0: single-shot RAG baseline — one hybrid search, pack top documents, answer once.

It deliberately reuses the same tools (through the same registry/MCP path), the same
citation validator and the same trace format as the agent, so the comparison isolates
"who decides what to retrieve" rather than plumbing differences.
"""

from __future__ import annotations

import json
from dataclasses import asdict

from .agent import RunResult
from .context import count_tokens, truncate_text
from .evidence import ABSTAIN_MARKER, EvidenceLedger
from .llm.client import ChatModel
from .llm.schema import ModelError, RateLimitError, Usage
from .prompts import BASELINE_SYSTEM, CITATION_REPAIR, PROMPT_VERSION
from .runtime.budget import BudgetExceeded
from .security import wrap_untrusted
from .tools.registry import ToolRegistry
from .trace import TraceWriter


QUERY_CHARS = 2000


class SingleShotRAG:
    def __init__(self, model: ChatModel, registry: ToolRegistry, top_k: int = 10, pack_tokens: int = 4000,
                 max_repairs: int = 1, trace_dir: str | None = None,
                 system_prompt: str = BASELINE_SYSTEM, on_text=None, on_event=None):
        self.model, self.registry = model, registry
        self.on_text, self.on_event = on_text, on_event
        self.top_k, self.pack_tokens, self.max_repairs = top_k, pack_tokens, max_repairs
        self.trace_dir, self.system_prompt = trace_dir, system_prompt

    def retrieve(self, question: str) -> tuple[list[str], list[dict]]:
        """Return (ranked ids, packed docs). Packing fills ``pack_tokens`` in rank order."""
        # the search tool caps queries at 2,000 characters; long questions are clipped (title comes first)
        search = self.registry.execute("hybrid_search", {"query": question[:QUERY_CHARS], "k": self.top_k}).output
        if search.is_error:
            raise ModelError(f"retrieval failed: {search.text[:200]}")
        ranked = [row["doc_id"] for row in (search.data or {}).get("results", [])]
        packed, used = [], 0
        for doc_id in ranked:
            remaining = self.pack_tokens - used
            if remaining < 80:
                break
            doc = self.registry.execute("read_evidence", {"doc_id": doc_id, "max_chars": 20000}).output
            if doc.is_error or not isinstance(doc.data, dict):
                continue
            text, _ = truncate_text(doc.data.get("text", ""), remaining - 40)
            packed.append({"doc_id": doc_id, "source": doc.data.get("source", ""), "text": text})
            used += count_tokens(text) + 40
        return ranked, packed

    def run(self, question: str, run_id: str | None = None) -> RunResult:
        trace = TraceWriter(self.trace_dir, run_id, observer=self.on_event)
        trace.emit("run_start", agent="R0", question=question, prompt_version=PROMPT_VERSION,
                   config={"top_k": self.top_k, "pack_tokens": self.pack_tokens})
        ledger = EvidenceLedger()
        usage, latency, wait, calls, repairs = Usage(), 0.0, 0.0, 0, 0
        status, answer, reason, validation = "no_answer", "", "", None
        ranked: list[str] = []
        try:
            ranked, packed = self.retrieve(question)
            ledger.add([d["doc_id"] for d in packed], "pack", 0, full_text=True)
            trace.emit("tool_call", name="hybrid_search+pack", executed=True, ranked=ranked,
                       packed=[d["doc_id"] for d in packed])
            documents = json.dumps({"results": packed}, ensure_ascii=False)
            messages = [{"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": f"{wrap_untrusted('retrieved_documents', documents)}\n\n"
                                                    f"Question:\n{question}"}]
            while True:
                kwargs = {"on_text": self.on_text} if self.on_text else {}
                response = self.model.complete(messages, stage="baseline", **kwargs)
                calls += 1
                usage, latency, wait = usage + response.usage, latency + response.latency_seconds, \
                    wait + response.wait_seconds
                trace.emit("model_call", stage="baseline", response={
                    "content": response.content, "model": response.model, "usage": asdict(response.usage),
                    "latency_seconds": round(response.latency_seconds, 3),
                    "wait_seconds": round(response.wait_seconds, 3), "tool_calls": []})
                answer = response.content.strip()
                if not answer and response.finish_reason == "length":
                    status, reason = "truncated", "max_output_tokens"
                    break
                validation = ledger.validate(answer)
                trace.emit("validation", **asdict(validation), attempt=repairs)
                if validation.ok:
                    status, reason = ("abstained" if validation.abstained else "answered"), "final_answer"
                    break
                if repairs >= self.max_repairs:
                    status, reason = "invalid_citations", validation.reason
                    break
                repairs += 1
                messages += [response.assistant_message(), {"role": "user", "content": CITATION_REPAIR.format(
                    reason=validation.reason, valid_ids=", ".join(ledger.order), marker=ABSTAIN_MARKER)}]
        except RateLimitError:
            trace.emit("run_end", status="rate_limited", answer=answer)
            raise
        except BudgetExceeded as exc:
            status, reason = "budget_exhausted", str(exc)
        except ModelError as exc:
            status, reason = "model_error", str(exc)
        trace.emit("run_end", status=status, answer=answer, stop_reason=reason, model_calls=calls,
                   usage=asdict(usage), evidence_order=ranked, citations=validation.cited if validation else [])
        return RunResult(status=status, answer=answer, citations=validation.cited if validation else [],
                         evidence_order=ranked, tool_calls=[], model_calls=calls, usage=usage,
                         latency_seconds=round(latency, 3), wait_seconds=round(wait, 3), steps=0,
                         repairs=repairs, stop_reason=reason, validation=asdict(validation) if validation else {},
                         run_id=trace.run_id, trace_path=str(trace.path) if trace.path else None,
                         evidence_seen=list(ledger.order), evidence_read=list(ledger.order))
