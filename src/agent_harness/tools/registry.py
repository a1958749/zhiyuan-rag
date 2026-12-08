"""Tool registry: the single place where tools are named, described, validated and executed."""

from __future__ import annotations

import time
from dataclasses import dataclass

from .base import Tool, ToolOutput, validate_arguments


@dataclass
class Execution:
    output: ToolOutput
    duration_seconds: float
    validation_errors: list[str]


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None):
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name {tool.name!r}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def subset(self, names: list[str]) -> "ToolRegistry":
        missing = [n for n in names if n not in self._tools]
        if missing:
            raise KeyError(f"unknown tools: {missing}")
        return ToolRegistry([self._tools[n] for n in names])

    def specs(self) -> list[dict]:
        return [tool.spec() for tool in self._tools.values()]

    def execute(self, name: str, arguments: dict) -> Execution:
        """Validate then run. Never raises: failures become error outputs for the model."""
        tool = self._tools.get(name)
        if tool is None:
            return Execution(ToolOutput(f"Error: unknown tool '{name}'. Available tools: {', '.join(self._tools)}",
                                        is_error=True), 0.0, [f"unknown tool {name}"])
        errors = validate_arguments(tool.parameters, arguments)
        if errors:
            return Execution(ToolOutput("Error: invalid arguments:\n- " + "\n- ".join(errors), is_error=True),
                             0.0, errors)
        started = time.perf_counter()
        try:
            output = tool.handler(arguments)
        except Exception as exc:  # tool bugs must not crash the loop
            output = ToolOutput(f"Error: tool '{name}' failed: {type(exc).__name__}: {exc}", is_error=True)
        return Execution(output, time.perf_counter() - started, [])
