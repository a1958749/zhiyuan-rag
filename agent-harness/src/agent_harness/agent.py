"""The agent loop.

    model ──tool_calls──▶ permission ─▶ validate ─▶ execute ─▶ shape ─▶ wrap ─┐
      ▲                                                                       │
      └────────────────────── tool messages appended ◀────────────────────────┘
    model ──final text──▶ citation validation ──fail──▶ one repair turn ──▶ stop

Stop conditions (first one wins): validated final answer · step limit · tool-call limit ·
duplicate-call limit (all three switch the model to "answer now" instead of failing) ·
model-call cap · cost budget · provider error.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from .config import AgentConfig
from .context import ContextManager, shape_tool_result
from .evidence import ABSTAIN_MARKER, EvidenceLedger, Validation, extract_doc_ids
from .llm.client import ChatModel
from .llm.schema import ModelError, ModelResponse, RateLimitError, Usage
from .prompts import (AGENT_SYSTEM, CITATION_REPAIR, COMPACTION_SYSTEM, FORCE_FINAL, PROMPT_VERSION,
                      RETRIEVE_FIRST)
from .runtime.budget import BudgetExceeded
from .security import PermissionPolicy, wrap_untrusted
from .tools.registry import ToolRegistry
from .trace import TraceWriter, message_digest

FULL_TEXT_TOOLS = {"read_evidence", "read_file"}
RETRIEVAL_TOOLS = {"hybrid_search", "exact_lookup", "read_evidence"}


@dataclass
class RunResult:
    status: str                      # answered | abstained | invalid_citations | truncated | no_answer | budget_exhausted | model_error | rate_limited
    answer: str
    citations: list[str]
    evidence_order: list[str]        # ranked evidence list used for coverage@k (first-seen order for agents)
    tool_calls: list[dict]
    model_calls: int
    usage: Usage
    latency_seconds: float
    wait_seconds: float
    steps: int
    duplicate_calls: int = 0
    repairs: int = 0
    compactions: int = 0
    retrieve_nudges: int = 0
    stop_reason: str = ""
    validation: dict = field(default_factory=dict)
    run_id: str = ""
    trace_path: str | None = None
    evidence_seen: list[str] = field(default_factory=list)  # every doc the model saw, search previews included
    evidence_read: list[str] = field(default_factory=list)  # docs whose full text the model read

    def to_dict(self) -> dict:
        data = asdict(self)
        data["usage"] = asdict(self.usage)
        return data


def _canonical(name: str, arguments_json: str) -> str:
    try:
        return name + json.dumps(json.loads(arguments_json or "{}"), sort_keys=True, ensure_ascii=False)
    except json.JSONDecodeError:
        return name + arguments_json.strip()


class Agent:
    def __init__(self, model: ChatModel, registry: ToolRegistry, config: AgentConfig | None = None,
                 policy: PermissionPolicy | None = None, trace_dir: str | None = None,
                 system_prompt: str = AGENT_SYSTEM, name: str = "agent",
                 on_text=None, on_event=None):
        self.model, self.registry = model, registry
        self.config = config or AgentConfig()
        self.policy = policy or PermissionPolicy(self.config.permission_mode)
        self.trace_dir, self.system_prompt, self.name = trace_dir, system_prompt, name
        self.on_text = on_text  # streaming callback for user-facing text (CLI); None = no streaming
        self.on_event = on_event  # trace-event observer (web UI)

    # ------------------------------------------------------------------------------
    def run(self, question: str, run_id: str | None = None) -> RunResult:
        cfg = self.config
        trace = TraceWriter(self.trace_dir, run_id, observer=self.on_event)
        ledger = EvidenceLedger()
        context = ContextManager(cfg.context_budget_tokens, cfg.keep_recent_tool_results, cfg.compaction,
                                 enabled=cfg.context_management, summarizer=self._summarize)
        messages: list[dict] = [{"role": "system", "content": self.system_prompt},
                                {"role": "user", "content": question}]
        state = {"model_calls": 0, "usage": Usage(), "latency": 0.0, "wait": 0.0, "steps": 0,
                 "tool_calls": [], "duplicates": 0, "repairs": 0, "compactions": 0, "retrieve_nudges": 0}
        can_retrieve = bool(RETRIEVAL_TOOLS & {s["function"]["name"] for s in self.registry.specs()})
        trace.emit("run_start", agent=self.name, question=question, prompt_version=PROMPT_VERSION,
                   config=asdict(cfg), tools=self.registry.specs())

        seen_calls: dict[str, int] = {}
        force_final_reason = ""
        status, answer, stop_reason, validation = "no_answer", "", "", None

        try:
            while True:
                if state["model_calls"] >= cfg.max_model_calls:
                    status, stop_reason = "budget_exhausted", "max_model_calls"
                    break
                if not force_final_reason:
                    if state["steps"] >= cfg.max_steps:
                        force_final_reason = "max_steps"
                    elif len(state["tool_calls"]) >= cfg.max_tool_calls:
                        force_final_reason = "max_tool_calls"
                    elif state["duplicates"] >= cfg.max_duplicate_calls:
                        force_final_reason = "duplicate_calls"
                    if force_final_reason:
                        messages.append({"role": "user", "content": FORCE_FINAL})
                        trace.emit("context", event="force_final", reason=force_final_reason)

                prepared, compaction = context.prepare(messages)
                if compaction:
                    state["compactions"] += 1
                    trace.emit("context", event="compaction", **asdict(compaction))
                response = self._call_model(prepared, trace, state, stage="agent",
                                            tools=self.registry.specs(),
                                            tool_choice="none" if force_final_reason else None)
                messages.append(response.assistant_message())

                if response.tool_calls and not force_final_reason:
                    state["steps"] += 1
                    for call in response.tool_calls:
                        messages.append(self._handle_tool_call(call, state, seen_calls, ledger, trace))
                    continue

                # ---- final answer candidate ------------------------------------------
                if response.tool_calls:  # model ignored tool_choice="none": answer each call to keep history valid
                    for call in response.tool_calls:
                        messages.append({"role": "tool", "tool_call_id": call.id,
                                         "content": "Not executed: tool budget exhausted."})
                answer = response.content.strip()
                if not answer and response.finish_reason == "length":
                    # reasoning models can spend the whole output budget before writing anything
                    status, stop_reason = "truncated", "max_output_tokens"
                    break
                validation = ledger.validate(answer, require_citations=cfg.require_citations)
                trace.emit("validation", **asdict(validation), attempt=state["repairs"])
                # Guard: an answer (or abstention) written before any retrieval cannot be fixed by "cite or
                # abstain" — there is nothing to cite. Send the model back to the tools once instead.
                if ((not validation.ok or validation.abstained) and can_retrieve and not state["tool_calls"]
                        and not force_final_reason and state["retrieve_nudges"] < 1):
                    state["retrieve_nudges"] += 1
                    trace.emit("context", event="retrieve_first", reason=validation.reason)
                    messages.append({"role": "user", "content": RETRIEVE_FIRST})
                    continue
                if validation.ok:
                    status = "abstained" if validation.abstained else "answered"
                    stop_reason = force_final_reason or "final_answer"
                    break
                if not answer and response.tool_calls:
                    status, stop_reason = "no_answer", "tools_after_budget"
                    break
                if state["repairs"] >= cfg.max_citation_repairs:
                    status, stop_reason = "invalid_citations", validation.reason
                    break
                state["repairs"] += 1
                force_final_reason = force_final_reason or "citation_repair"
                messages.append({"role": "user", "content": CITATION_REPAIR.format(
                    reason=validation.reason, valid_ids=", ".join(ledger.order) or "(none)",
                    marker=ABSTAIN_MARKER)})
        except RateLimitError as exc:
            status, stop_reason = "rate_limited", f"{exc} cooldown={exc.cooldown_seconds}s"
            self._finish(trace, status, answer, stop_reason, state, ledger, validation)
            raise
        except BudgetExceeded as exc:
            status, stop_reason = "budget_exhausted", str(exc)
        except ModelError as exc:
            status, stop_reason = "model_error", str(exc)

        return self._finish(trace, status, answer, stop_reason, state, ledger, validation)

    # ------------------------------------------------------------------------------
    def _call_model(self, messages: list[dict], trace: TraceWriter, state: dict, stage: str,
                    tools: list[dict] | None = None, tool_choice: str | None = None,
                    max_tokens: int | None = None) -> ModelResponse:
        state["model_calls"] += 1
        kwargs = {"on_text": self.on_text} if self.on_text and stage == "agent" else {}
        response = self.model.complete(messages, tools=tools, stage=stage, max_tokens=max_tokens,
                                       tool_choice=tool_choice, **kwargs)
        state["usage"] = state["usage"] + response.usage
        state["latency"] += response.latency_seconds
        state["wait"] += response.wait_seconds
        trace.emit("model_call", stage=stage, request={
            "messages": len(messages), "digest": message_digest(messages),
            "tools": [t["function"]["name"] for t in tools or []], "tool_choice": tool_choice,
        }, response={
            "content": response.content, "model": response.model, "finish_reason": response.finish_reason,
            "tool_calls": [{"id": c.id, "name": c.name, "arguments_json": c.arguments_json}
                           for c in response.tool_calls],
            "usage": asdict(response.usage), "latency_seconds": round(response.latency_seconds, 3),
            "wait_seconds": round(response.wait_seconds, 3), "attempts": response.attempts,
        })
        return response

    def _handle_tool_call(self, call, state: dict, seen_calls: dict, ledger: EvidenceLedger,
                          trace: TraceWriter) -> dict:
        cfg = self.config
        key = _canonical(call.name, call.arguments_json)
        record = {"step": state["steps"], "name": call.name, "arguments_json": call.arguments_json,
                  "executed": False}

        def reply(text: str, **extra) -> dict:
            record.update(extra)
            if record.get("executed"):
                state["tool_calls"].append(record)
            trace.emit("tool_call", **record, shown=text)
            return {"role": "tool", "tool_call_id": call.id, "content": text}

        if key in seen_calls:
            state["duplicates"] += 1
            return reply(f"Duplicate call: identical {call.name} call already executed at step "
                         f"{seen_calls[key]}; its result is above. Use the evidence you have or try a "
                         f"different query.", outcome="duplicate")
        if len(state["tool_calls"]) >= cfg.max_tool_calls:
            return reply("Not executed: tool-call budget exhausted.", outcome="budget")
        try:
            arguments = call.parse_arguments()
        except ValueError as exc:
            return reply(f"Error: {exc}. Re-issue the call with a valid JSON object.", outcome="bad_json")
        record["arguments"] = arguments
        tool = self.registry.get(call.name)
        if tool is not None:
            decision = self.policy.decide(tool, arguments)
            if not decision.allowed:
                return reply(f"Permission denied: {decision.reason}.", outcome="denied")
        execution = self.registry.execute(call.name, arguments)
        output = execution.output
        if execution.validation_errors:
            return reply(output.text, outcome="invalid_arguments", errors=execution.validation_errors)

        seen_calls[key] = state["steps"]
        doc_ids = extract_doc_ids(output.data) if output.data is not None else []
        if not output.is_error:
            ledger.add(doc_ids, call.name, state["steps"], full_text=call.name in FULL_TEXT_TOOLS)
        shown, truncated = (shape_tool_result(output.text, cfg.tool_result_max_tokens)
                            if cfg.context_management else (output.text, False))
        return reply(wrap_untrusted(call.name, shown), executed=True,
                     outcome="error" if output.is_error else "ok", doc_ids=doc_ids,
                     duration_seconds=round(execution.duration_seconds, 4), truncated=truncated,
                     result_full=output.text, risk=tool.risk if tool else None)

    def _summarize(self, content: str) -> str:
        response = self.model.complete([{"role": "system", "content": COMPACTION_SYSTEM},
                                        {"role": "user", "content": content}], stage="compaction",
                                       max_tokens=200)
        return response.content.strip()

    def _finish(self, trace: TraceWriter, status: str, answer: str, stop_reason: str, state: dict,
                ledger: EvidenceLedger, validation: Validation | None) -> RunResult:
        result = RunResult(
            status=status, answer=answer, citations=validation.cited if validation else [],
            evidence_order=list(ledger.order), tool_calls=[
                {k: v for k, v in c.items() if k != "result_full"} for c in state["tool_calls"]],
            model_calls=state["model_calls"], usage=state["usage"], latency_seconds=round(state["latency"], 3),
            wait_seconds=round(state["wait"], 3), steps=state["steps"], duplicate_calls=state["duplicates"],
            repairs=state["repairs"], compactions=state["compactions"], stop_reason=stop_reason,
            retrieve_nudges=state["retrieve_nudges"],
            validation=asdict(validation) if validation else {}, run_id=trace.run_id,
            trace_path=str(trace.path) if trace.path else None, evidence_seen=list(ledger.order),
            evidence_read=[d for d in ledger.order if ledger.seen[d].get("full_text")])
        trace.emit("run_end", status=status, answer=answer, stop_reason=stop_reason,
                   model_calls=result.model_calls, usage=asdict(result.usage),
                   evidence_order=result.evidence_order, citations=result.citations)
        return result
