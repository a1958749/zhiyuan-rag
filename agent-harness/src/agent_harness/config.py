"""Configuration: one JSON file, explicit defaults, secrets only from the environment."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass
class ProviderConfig:
    """An OpenAI-compatible Chat Completions endpoint."""

    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-chat"
    api_key_env: str = "HARNESS_API_KEY"
    timeout_seconds: float = 120.0
    # Transport retries for 5xx / network errors. Rate limits are never blindly retried.
    retries: int = 1
    # Minimum seconds between request starts (shared through a state file).
    min_interval_seconds: float = 0.0
    pacing_state_path: str | None = None
    # Cooldown applied after a rate-limit response that carries no Retry-After.
    rate_limit_cooldown_seconds: float = 1800.0
    temperature: float = 0.0
    # Ask for token usage in streamed responses (some gateways reject stream_options).
    stream_usage: bool = True
    max_output_tokens: int = 2048
    # Optional prices (per million tokens) for the cost ledger; None = unknown.
    input_price_per_million: float | None = None
    output_price_per_million: float | None = None
    extra_body: dict = field(default_factory=dict)

    def api_key(self) -> str:
        key = os.environ.get(self.api_key_env, "")
        if not key:
            raise RuntimeError(f"environment variable {self.api_key_env} is not set")
        key = key.strip()
        if not key.isascii():
            bad = next(i for i, ch in enumerate(key) if not ch.isascii())
            raise RuntimeError(
                f"{self.api_key_env} contains non-ASCII characters starting at position {bad} "
                "(masked dots or full-width characters were probably pasted); set it again with the real key")
        return key


@dataclass
class AgentConfig:
    """Loop limits and context policy."""

    max_steps: int = 6                 # model turns that may request tools
    max_tool_calls: int = 8            # total executed tool calls per run
    max_duplicate_calls: int = 2       # identical calls tolerated before stopping
    max_citation_repairs: int = 1      # times the model may fix an invalid final answer
    max_model_calls: int = 12          # hard cap including repairs/compaction
    context_budget_tokens: int = 24000
    tool_result_max_tokens: int = 3000  # above typical results (search ~1.8k, read ~1.4k, max ~2.5k); shapes outliers only
    keep_recent_tool_results: int = 2  # newest tool results never masked
    context_management: bool = True    # False = A2-ctx ablation (no truncation/masking)
    compaction: str = "mask"           # "mask" (deterministic) | "summarize" (LLM) | "off"
    permission_mode: str = "read-only"  # read-only | ask | auto
    require_citations: bool = True     # final answers must cite retrieved evidence


@dataclass
class RetrievalConfig:
    """How the harness reaches the retrieval MCP server."""

    index_path: str = "F:/DevSupportCopilot/devsupport/indexes/raw"
    embedder_url: str = "http://127.0.0.1:8093"
    embedder: str = "http"  # http | hash (tests/demo only)
    server_command: list[str] = field(default_factory=list)  # empty = this interpreter


@dataclass
class MCPServerConfig:
    """Any stdio MCP server, e.g. {"name": "fs", "command": "npx",
    "args": ["-y", "@modelcontextprotocol/server-filesystem", "F:/notes"]}."""

    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    enabled: bool = True
    prefix_tools: bool = False   # expose tools as "<name>__<tool>" (always done on name collisions)
    start_timeout: float = 120.0


@dataclass
class EvalConfig:
    queries_path: str = "F:/DevSupportCopilot/devsupport/data/queries.parquet"
    split_path: str = "F:/DevSupportCopilot/devsupport/reports/split.json"
    output_dir: str = "runs"
    baseline_top_k: int = 10
    baseline_pack_tokens: int = 4000
    judge: bool = True
    max_total_model_calls: int = 3000
    cooldown_seconds: float = 1800.0
    max_cooldowns: int = 6
    # Optional independent second judge (a different model on the judge's endpoint). After an eval it
    # grades every answer again into judge2_* fields; the report shows both judges and their agreement.
    second_judge_model: str | None = None


@dataclass
class HarnessConfig:
    provider: ProviderConfig = field(default_factory=ProviderConfig)
    judge_provider: ProviderConfig | None = None
    agent: AgentConfig = field(default_factory=AgentConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    mcp_servers: list[MCPServerConfig] = field(default_factory=list)
    # Optional prompt overrides: {"agent": path, "baseline": path, "general": path}
    prompts: dict[str, str] = field(default_factory=dict)
    workspace: str = "."
    trace_dir: str = "runs/traces"

    def to_dict(self) -> dict:
        return asdict(self)


def _build(cls, values: dict | None):
    values = values or {}
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**values)


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> HarnessConfig:
    """Load JSON config; unknown keys fail loudly so typos never silently change behaviour."""
    raw: dict = {}
    if path:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    for dotted, value in (overrides or {}).items():
        node = raw
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value
    top_known = {f.name for f in fields(HarnessConfig)}
    unknown = set(raw) - top_known
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")
    return HarnessConfig(
        provider=_build(ProviderConfig, raw.get("provider")),
        judge_provider=_build(ProviderConfig, raw["judge_provider"]) if raw.get("judge_provider") else None,
        agent=_build(AgentConfig, raw.get("agent")),
        retrieval=_build(RetrievalConfig, raw.get("retrieval")),
        eval=_build(EvalConfig, raw.get("eval")),
        mcp_servers=[_build(MCPServerConfig, item) for item in raw.get("mcp_servers", [])],
        prompts=dict(raw.get("prompts", {})),
        workspace=raw.get("workspace", "."),
        trace_dir=raw.get("trace_dir", "runs/traces"),
    )
