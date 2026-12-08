"""Wiring: model client, MCP servers (retrieval + any configured ones), runnable conditions."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from typing import Callable

from .agent import Agent
from .baseline import SingleShotRAG
from .docsgpt_baseline import DocsGPTClassicRAG
from .config import HarnessConfig, MCPServerConfig
from .llm.client import ChatModel, OpenAICompatClient
from .prompts import AGENT_SYSTEM, AGENT_SYSTEM_SEARCH_ONLY, BASELINE_SYSTEM, GENERAL_SYSTEM, for_domain
from .runtime.budget import CostLedger
from .security import PermissionPolicy, cli_approver
from .tools.base import Tool
from .tools.builtin import workspace_tools
from .tools.mcp_client import MCPToolSource
from .tools.registry import ToolRegistry

RETRIEVAL_TOOLS = ["hybrid_search", "exact_lookup", "read_evidence"]
WIDE_TOP_K, WIDE_PACK_TOKENS = 20, 12000   # R0-wide: about the evidence volume A2 reads per question
TIGHT_CONTEXT_TOKENS = 8000                 # A2-tight: compaction starts at 0.75 x 8,000 tokens
CONDITIONS = {
    "R0": "single-shot RAG baseline (hybrid_search once, pack, answer)",
    "A1": "agent, hybrid_search only",
    "A2": "agent, hybrid_search + exact_lookup + read_evidence",
    "A2-ctx": "A2 without context management (no truncation, no compaction)",
    "D0": "DocsGPT's native ClassicRAG reproduced: dense top 6, DocsGPT default prompt, no citation check",
    "R0-wide": "single-shot RAG reading as much as an agent does (top 20, packed into 12,000 tokens)",
    "A2-tight": "A2 under an 8,000-token context budget, so observation masking actually kicks in",
    "general": "general agent: workspace file tools + retrieval + every configured MCP server",
}


def retrieval_server_command(config: HarnessConfig, index_path: str | None = None,
                             embedder: str | None = None) -> tuple[str, list[str]]:
    if config.retrieval.server_command and index_path is None:
        command, *args = config.retrieval.server_command
        return command, args
    return sys.executable, ["-m", "agent_harness.retrieval.server", "--index", index_path or config.retrieval.index_path,
                            "--embedder", embedder or config.retrieval.embedder,
                            "--embedder-url", config.retrieval.embedder_url]


def _warn(message: str) -> None:
    print(f"[harness] {message}", file=sys.stderr, flush=True)


class Session:
    """Owns long-lived resources (HTTP client, MCP server processes) for one CLI invocation."""

    def __init__(self, config: HarnessConfig, model: ChatModel | None = None, ledger: CostLedger | None = None,
                 retrieval: bool = True, interactive: bool = False, external: bool = True):
        self.config = config
        self.ledger = ledger or CostLedger(max_calls=config.eval.max_total_model_calls,
                                           input_price=config.provider.input_price_per_million,
                                           output_price=config.provider.output_price_per_million)
        self.model = model or OpenAICompatClient(config.provider, ledger=self.ledger)
        self.judge_model = (OpenAICompatClient(config.judge_provider, ledger=self.ledger)
                            if config.judge_provider else self.model)
        self.interactive = interactive
        self.sources: list[MCPToolSource] = []
        self.registry = ToolRegistry()          # retrieval tools (used by R0/A*)
        self.external_tools: list[Tool] = []    # tools from configured MCP servers (used by "general")
        self.warnings: list[str] = []
        self.domain: str | None = None          # None = the evaluation corpus; else a user knowledge base
        self._retrieval: MCPToolSource | None = None
        try:
            if retrieval:
                command, args = retrieval_server_command(config)
                source = MCPToolSource(command, args, name="retrieval").start()
                self._retrieval = source
                self.sources.append(source)
                for tool in source.tools():
                    self.registry.register(tool)
            if external:
                for server in config.mcp_servers:
                    if server.enabled:
                        self._start_external(server)
        except BaseException:
            self.close()
            raise

    def _start_external(self, server: MCPServerConfig) -> None:
        try:
            source = MCPToolSource(server.command, server.args, env=server.env, name=server.name,
                                   start_timeout=server.start_timeout).start()
        except Exception as exc:  # one broken server must not take the whole session down
            message = f"MCP server '{server.name}' unavailable: {exc}"
            self.warnings.append(message)
            _warn(message)
            return
        self.sources.append(source)
        taken = set(self.registry.names()) | {t.name for t in self.external_tools} | {
            "list_dir", "read_file", "grep", "write_file"}
        for tool in source.tools():
            name = tool.name
            if server.prefix_tools or name in taken:
                name = f"{server.name}__{tool.name}"
            taken.add(name)
            self.external_tools.append(replace(tool, name=name))

    def close(self) -> None:
        for source in self.sources:
            source.close()
        self.sources = []
        close = getattr(self.model, "close", None)
        if close:
            close()

    def use_index(self, index_path: str, embedder: str = "http", domain: str | None = None) -> None:
        """Serve retrieval from another index (e.g. a knowledge base built by ``harness ingest``).

        The new retrieval server is started first; only when it is up are the tools swapped and the
        old server stopped, so a failed switch leaves the session as it was."""
        command, args = retrieval_server_command(self.config, index_path, embedder)
        source = MCPToolSource(command, args, name="retrieval").start()
        registry = ToolRegistry()
        for tool in source.tools():
            registry.register(tool)
        old, self._retrieval, self.registry, self.domain = self._retrieval, source, registry, domain
        self.sources = [s for s in self.sources if s is not old] + [source]
        if old:
            old.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------------------
    def prompt(self, key: str, default: str) -> str:
        path = self.config.prompts.get(key)
        return Path(path).read_text(encoding="utf-8") if path else default

    def runner(self, condition: str, trace_dir: str | None = None,
               on_text: Callable[[str], None] | None = None,
               on_event: Callable[[dict], None] | None = None):
        cfg = self.config
        trace_dir = trace_dir or cfg.trace_dir
        agent_prompt = for_domain(self.prompt("agent", AGENT_SYSTEM), self.domain)
        baseline_prompt = for_domain(self.prompt("baseline", BASELINE_SYSTEM), self.domain)

        def agent(registry: ToolRegistry, agent_cfg=None, name=condition, prompt=agent_prompt, policy=None):
            return Agent(self.model, registry, agent_cfg or cfg.agent, policy=policy, trace_dir=trace_dir,
                         system_prompt=prompt, name=name, on_text=on_text, on_event=on_event)

        if condition == "R0":
            return SingleShotRAG(self.model, self.registry, cfg.eval.baseline_top_k, cfg.eval.baseline_pack_tokens,
                                 cfg.agent.max_citation_repairs, trace_dir, system_prompt=baseline_prompt,
                                 on_text=on_text, on_event=on_event)
        if condition == "D0":  # comparison with DocsGPT's own pipeline
            return DocsGPTClassicRAG(self.model, self.registry, trace_dir=trace_dir, on_text=on_text,
                                     on_event=on_event)
        if condition == "R0-wide":  # fairness check: is the agent better only because it reads more?
            return SingleShotRAG(self.model, self.registry, WIDE_TOP_K, WIDE_PACK_TOKENS,
                                 cfg.agent.max_citation_repairs, trace_dir, system_prompt=baseline_prompt,
                                 on_text=on_text, on_event=on_event)
        if condition == "A1":
            return agent(self.registry.subset(["hybrid_search"]),
                         prompt=for_domain(self.prompt("agent_search_only", AGENT_SYSTEM_SEARCH_ONLY), self.domain))
        if condition == "A2":
            return agent(self.registry.subset(RETRIEVAL_TOOLS))
        if condition == "A2-ctx":
            return agent(self.registry.subset(RETRIEVAL_TOOLS),
                         replace(cfg.agent, context_management=False, compaction="off"))
        if condition == "A2-tight":  # context-management stress test
            return agent(self.registry.subset(RETRIEVAL_TOOLS),
                         replace(cfg.agent, context_budget_tokens=TIGHT_CONTEXT_TOKENS))
        if condition in ("general", "workspace"):
            tools = [t for t in self.registry._tools.values() if t.name != "dense_search"] + self.external_tools + workspace_tools(
                Path(cfg.workspace), include_write=cfg.agent.permission_mode != "read-only")
            policy = PermissionPolicy(cfg.agent.permission_mode, cli_approver if self.interactive else None)
            return agent(ToolRegistry(tools), replace(cfg.agent, require_citations=False), name="general",
                         prompt=self.prompt("general", GENERAL_SYSTEM), policy=policy)
        raise ValueError(f"unknown condition {condition!r}; choose from {list(CONDITIONS)}")
