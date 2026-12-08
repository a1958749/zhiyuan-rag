"""D0: DocsGPT's native ClassicRAG pipeline, reproduced so it can run on the same questions, model and judges.

What is reproduced from DocsGPT (commit ``DOCSGPT_COMMIT``), for a single question with no chat history:

* retrieval: dense vector search only, keep the top ``chunks`` = 6 (``ClassicRAG`` default); no query
  rephrase (DocsGPT rephrases only when there is chat history)
* documents: ``format_docs_for_prompt`` — ``<document index="n"><source>file name</source><content>…``
* user turn: ``<documents>…</documents>`` + the citation-aware guard sentence + the question
* system prompt: the rendered ``default`` preset (``DOCSGPT_SYSTEM``)
* no citation validation and no repair: DocsGPT shows sources next to the answer instead

What is deliberately the same as the other conditions: the corpus and its index, the embedding model
(DocsGPT's stock embedder would be a different variable), the generation model and its settings, the
judges. So D0 vs R0 isolates "DocsGPT's retrieval + prompt" vs "hybrid retrieval + this harness's prompt".
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict
from pathlib import PurePosixPath

from .agent import RunResult
from .llm.client import ChatModel
from .llm.schema import ModelError, RateLimitError, Usage
from .prompts import DOCSGPT_COMMIT, DOCSGPT_DOCUMENT_GUARD_CITED, DOCSGPT_SYSTEM
from .runtime.budget import BudgetExceeded
from .tools.registry import ToolRegistry
from .trace import TraceWriter

DOCSGPT_CHUNKS = 6                       # ClassicRAG(chunks=6)
DOC_CHARS = 20000                        # a whole corpus chunk; DocsGPT's 45k-token budget never binds at 6
QUERY_CHARS = 2000                       # the search tool's limit (the embedder truncates long queries anyway)
_CITE = re.compile(r"\[(\d{1,2})\]")
_CHUNK_SUFFIX = re.compile(r"_\d+_\d+$")


def source_label(doc_id: str) -> str:
    """DocsGPT's ``labels_from_metadata``: the file's base name (``…/faiss.py_37093_45867`` -> ``faiss.py``)."""
    return PurePosixPath(_CHUNK_SUFFIX.sub("", doc_id)).name or doc_id


def format_documents(docs: list[dict]) -> str:
    """``format_docs_for_prompt`` from DocsGPT."""
    parts = []
    for i, doc in enumerate(docs, start=1):
        lines = [f'<document index="{i}">', f"<source>{doc['source']}</source>",
                 f"<content>\n{doc['text']}\n</content>", "</document>"]
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


class DocsGPTClassicRAG:
    def __init__(self, model: ChatModel, registry: ToolRegistry, chunks: int = DOCSGPT_CHUNKS,
                 trace_dir: str | None = None, on_text=None, on_event=None, date: str | None = None):
        self.model, self.registry, self.chunks = model, registry, chunks
        self.trace_dir, self.on_text, self.on_event = trace_dir, on_text, on_event
        self.system_prompt = DOCSGPT_SYSTEM.replace("@@DATE@@", date or time.strftime("%Y-%m-%d"))

    def retrieve(self, question: str) -> list[dict]:
        search = self.registry.execute("dense_search", {"query": question[:QUERY_CHARS], "k": self.chunks}).output
        if search.is_error:
            raise ModelError(f"retrieval failed: {search.text[:200]}")
        docs = []
        for row in (search.data or {}).get("results", []):
            doc = self.registry.execute("read_evidence", {"doc_id": row["doc_id"], "max_chars": DOC_CHARS}).output
            if not doc.is_error and isinstance(doc.data, dict):
                docs.append({"doc_id": row["doc_id"], "source": source_label(row["doc_id"]),
                             "text": doc.data.get("text", "")})
        return docs

    def messages(self, question: str, docs: list[dict]) -> list[dict]:
        user = question
        if docs:
            user = f"<documents>\n{format_documents(docs)}\n</documents>\n{DOCSGPT_DOCUMENT_GUARD_CITED}\n\n{question}"
        return [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": user}]

    def run(self, question: str, run_id: str | None = None) -> RunResult:
        trace = TraceWriter(self.trace_dir, run_id, observer=self.on_event)
        trace.emit("run_start", agent="D0", question=question, prompt_version=f"docsgpt-{DOCSGPT_COMMIT[:8]}",
                   config={"chunks": self.chunks, "retrieval": "dense_search"})
        usage, latency, wait, calls = Usage(), 0.0, 0.0, 0
        status, answer, reason, docs = "no_answer", "", "", []
        try:
            docs = self.retrieve(question)
            trace.emit("tool_call", name="dense_search+read", executed=True, ranked=[d["doc_id"] for d in docs])
            kwargs = {"on_text": self.on_text} if self.on_text else {}
            response = self.model.complete(self.messages(question, docs), stage="baseline", **kwargs)
            calls = 1
            usage, latency, wait = response.usage, response.latency_seconds, response.wait_seconds
            trace.emit("model_call", stage="baseline", response={
                "content": response.content, "model": response.model, "usage": asdict(response.usage),
                "latency_seconds": round(response.latency_seconds, 3),
                "wait_seconds": round(response.wait_seconds, 3), "tool_calls": []})
            answer = response.content.strip()
            if not answer:
                status, reason = ("truncated", "max_output_tokens") if response.finish_reason == "length" \
                    else ("no_answer", "empty_answer")
            else:
                status, reason = "answered", "final_answer"
        except RateLimitError:
            trace.emit("run_end", status="rate_limited", answer=answer)
            raise
        except BudgetExceeded as exc:
            status, reason = "budget_exhausted", str(exc)
        except ModelError as exc:
            status, reason = "model_error", str(exc)
        ids = [d["doc_id"] for d in docs]
        cited = []
        for n in _CITE.findall(answer):          # [n] -> the n-th document, for cited-evidence coverage
            if 1 <= int(n) <= len(ids) and ids[int(n) - 1] not in cited:
                cited.append(ids[int(n) - 1])
        trace.emit("run_end", status=status, answer=answer, stop_reason=reason, model_calls=calls,
                   usage=asdict(usage), evidence_order=ids, citations=cited)
        return RunResult(status=status, answer=answer, citations=cited, evidence_order=ids, tool_calls=[],
                         model_calls=calls, usage=usage, latency_seconds=round(latency, 3),
                         wait_seconds=round(wait, 3), steps=0, repairs=0, stop_reason=reason, validation={},
                         run_id=trace.run_id, trace_path=str(trace.path) if trace.path else None,
                         evidence_seen=list(ids), evidence_read=list(ids))
