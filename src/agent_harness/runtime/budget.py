"""Cost ledger: counts calls/tokens, prices them when prices are known, enforces hard caps."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..llm.schema import Usage


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class LedgerTotals:
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float | None = 0.0
    rate_limited: int = 0
    by_stage: dict = field(default_factory=dict)


class CostLedger:
    """Thread-safe accounting. ``max_calls`` is checked *before* each call (fail closed)."""

    def __init__(self, max_calls: int | None = None, input_price: float | None = None,
                 output_price: float | None = None, path: str | Path | None = None):
        self.max_calls = max_calls
        self.input_price, self.output_price = input_price, output_price
        self.path = Path(path) if path else None
        self.totals = LedgerTotals(cost=0.0 if input_price is not None and output_price is not None else None)
        self._lock = threading.Lock()
        if self.path and self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.totals = LedgerTotals(**data)

    def check(self) -> None:
        with self._lock:
            if self.max_calls is not None and self.totals.model_calls >= self.max_calls:
                raise BudgetExceeded(f"model call budget exhausted ({self.max_calls})")

    def record(self, usage: Usage, stage: str = "agent") -> None:
        with self._lock:
            t = self.totals
            t.model_calls += 1
            t.input_tokens += usage.input_tokens
            t.output_tokens += usage.output_tokens
            if self.input_price is not None and self.output_price is not None:
                t.cost = (t.cost or 0.0) + (usage.input_tokens * self.input_price
                                            + usage.output_tokens * self.output_price) / 1e6
            elif usage.cost:  # no configured prices: use what the provider reports per call
                t.cost = round((t.cost or 0.0) + usage.cost, 6)
            stage_totals = t.by_stage.setdefault(stage, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
            stage_totals["calls"] += 1
            stage_totals["input_tokens"] += usage.input_tokens
            stage_totals["output_tokens"] += usage.output_tokens
            self._flush()

    def record_rate_limit(self) -> None:
        with self._lock:
            self.totals.rate_limited += 1
            self._flush()

    def _flush(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(asdict(self.totals), ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(self.path)

    def snapshot(self) -> dict:
        with self._lock:
            return asdict(self.totals)
