"""Resumable evaluation runner.

* Question-major order: every question is run under all conditions before moving on, so an
  interrupted run still yields fully paired data.
* Optional parallel workers (``workers``): runs are claimed in question-major order, records are
  appended under a lock, and a rate limit seen by any worker pauses all of them (one shared cooldown).
* Append-only ``records.jsonl``; a (condition, qid) pair that already has a record is skipped
  on restart. Rate-limited attempts are never recorded as results — they are retried after
  a cooldown, and failures are never silently re-run once recorded.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Callable

from ..agent import RunResult
from ..llm.schema import RateLimitError
from ..runtime.budget import BudgetExceeded
from .dataset import Question
from .judge import judge_answer
from .metrics import ranked_metrics, set_coverage


def _log(message: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + message, flush=True)


class EvalRunner:
    def __init__(self, session, questions: dict[str, Question], out_dir: str | Path, judge: bool = True,
                 cooldown_seconds: float = 1800.0, max_cooldowns: int = 6,
                 sleep: Callable[[float], None] = time.sleep, workers: int = 1):
        self.session, self.questions = session, questions
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.records_path = self.out / "records.jsonl"
        self.judge = judge
        self.cooldown_seconds, self.max_cooldowns = cooldown_seconds, max_cooldowns
        self.sleep = sleep
        self.workers = max(1, workers)
        self.cooldowns_used = 0
        self._lock = threading.Lock()          # records file, counters, cooldown state
        self._paused_until = 0.0               # shared cooldown: a rate limit pauses every worker
        self._clock = time.monotonic

    def completed(self) -> set[tuple[str, str]]:
        if not self.records_path.is_file():
            return set()
        done = set()
        for line in self.records_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["condition"], row["qid"]))
        return done

    def _wait_if_paused(self) -> None:
        with self._lock:
            remaining = self._paused_until - self._clock()
        if remaining > 0:
            self.sleep(remaining)

    def _with_cooldown(self, label: str, fn: Callable):
        while True:
            self._wait_if_paused()
            try:
                return fn()
            except RateLimitError as exc:
                with self._lock:
                    now = self._clock()
                    if now < self._paused_until:   # another worker already started this cooldown
                        wait = self._paused_until - now
                        shared = True
                    else:
                        if self.cooldowns_used >= self.max_cooldowns:
                            raise
                        self.cooldowns_used += 1
                        wait = max(exc.cooldown_seconds, self.cooldown_seconds)
                        self._paused_until = until = now + wait
                        shared = False
                if not shared:
                    _log(f"rate limited during {label} ({exc}); cooldown {wait:.0f}s "
                         f"[{self.cooldowns_used}/{self.max_cooldowns}] body={exc.body[:120]!r}")
                    self._append_event({"event": "rate_limit", "label": label, "status": exc.status,
                                        "body": exc.body[:300], "cooldown_seconds": wait, "time": time.time()})
                self.sleep(wait)
                if not shared:  # the worker that started the cooldown ends it
                    with self._lock:
                        if self._paused_until == until:
                            self._paused_until = 0.0

    def _append_event(self, event: dict) -> None:
        with (self.out / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    def run(self, qids: list[str], conditions: list[str]) -> dict:
        done = self.completed()
        todo = [(q, c) for q in qids for c in conditions if (c, q) not in done]
        _log(f"{len(todo)} runs to do ({len(done)} already recorded, {self.workers} worker(s)) -> {self.records_path}")
        state = {"next": 0, "finished": 0, "stopped": None}

        def claim():
            with self._lock:
                if state["stopped"] or state["next"] >= len(todo):
                    return None
                state["next"] += 1
                return todo[state["next"] - 1]

        def worker():
            while (item := claim()) is not None:
                stop = self._run_one(*item, total=len(todo), state=state)
                if stop:
                    with self._lock:
                        state["stopped"] = state["stopped"] or stop

        if self.workers == 1:
            worker()
        else:
            threads = [threading.Thread(target=worker, name=f"eval-{i}", daemon=True) for i in range(self.workers)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        summary = {"completed": len(self.completed()), "stopped": state["stopped"],
                   "ledger": self.session.ledger.snapshot(), "cooldowns": self.cooldowns_used}
        (self.out / "run_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
        return summary

    def _run_one(self, qid: str, condition: str, total: int, state: dict) -> str | None:
        """Run, judge and record one (question, condition). Returns a stop reason, or None to go on."""
        question = self.questions[qid]
        runner = self.session.runner(condition, trace_dir=str(self.out / "traces" / condition))
        started = time.perf_counter()
        try:
            result: RunResult = self._with_cooldown(
                f"{condition}/{qid}",
                lambda: runner.run(question.prompt, run_id=f"{qid}-{time.strftime('%Y%m%d%H%M%S')}"))
            judgement = {"score": None, "reason": "judge disabled", "called": False}
            if self.judge:
                judgement = self._with_cooldown(
                    f"judge {condition}/{qid}",
                    lambda: judge_answer(self.session.judge_model, question, result.answer))
        except BudgetExceeded as exc:
            return f"budget: {exc}"
        except RateLimitError as exc:
            return f"rate limit persisted after {self.cooldowns_used} cooldowns: {exc}"
        except Exception as exc:  # harness bug or infrastructure failure: record and continue
            record = {"condition": condition, "qid": qid, "status": "harness_error",
                      "error": f"{type(exc).__name__}: {exc}", "wall_seconds": time.perf_counter() - started}
            index = self._write(record, state)
            _log(f"[{index}/{total}] {condition} {qid} harness_error: {exc}")
            return None
        record = self._record(condition, question, result, judgement, time.perf_counter() - started)
        index = self._write(record, state)
        _log(f"[{index}/{total}] {condition} {qid} {result.status} calls={result.model_calls} "
             f"tools={len(result.tool_calls)} cov@10={record['metrics'].get('coverage@10', 0):.2f} "
             f"judge={judgement.get('score')} latency={result.latency_seconds:.1f}s wait={result.wait_seconds:.1f}s")
        return None

    def _record(self, condition: str, question: Question, result: RunResult, judgement: dict, wall: float) -> dict:
        return {
            "condition": condition, "qid": question.qid, "status": result.status,
            "answer": result.answer, "citations": result.citations, "evidence_order": result.evidence_order,
            "metrics": ranked_metrics(result.evidence_order, question),
            "evidence_seen": result.evidence_seen,
            "seen_coverage": set_coverage(result.evidence_seen or result.evidence_order, question),
            "read_coverage": set_coverage(result.evidence_read, question),
            "cited_coverage": set_coverage(result.citations, question),
            "judge_score": judgement.get("score"), "judge_reason": judgement.get("reason"),
            "nugget_recall": judgement.get("nugget_recall"), "nuggets_covered": judgement.get("covered"),
            "model_calls": result.model_calls, "input_tokens": result.usage.input_tokens,
            "output_tokens": result.usage.output_tokens, "reasoning_tokens": result.usage.reasoning_tokens,
            "cost": result.usage.cost, "latency_seconds": result.latency_seconds,
            "wait_seconds": result.wait_seconds, "wall_seconds": round(wall, 3), "steps": result.steps,
            "tool_calls": [c["name"] for c in result.tool_calls], "duplicate_calls": result.duplicate_calls,
            "repairs": result.repairs, "compactions": result.compactions, "retrieve_nudges": result.retrieve_nudges, "stop_reason": result.stop_reason,
            "run_id": result.run_id, "trace_path": result.trace_path,
        }

    def _write(self, record: dict, state: dict | None = None) -> int:
        with self._lock:
            with self.records_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            if state is None:
                return 0
            state["finished"] += 1
            return state["finished"]
