"""Re-run only the judge over an existing run's answers (no agent calls).

Two uses:

* after a judge fix (``target="judge"``): the primary judge fields are replaced;
* a second, independent judge (``target="judge2"``, e.g. a different model): its verdicts are stored
  next to the primary ones (``judge2_score``, ``nugget_recall2`` ...) so the report can show both and
  how well they agree.

Answers in ``records.jsonl`` are never changed. The original file is copied to
``records.jsonl.bak-<timestamp>`` first, and the file is rewritten after every record so an
interrupted run loses nothing.
"""

from __future__ import annotations

import json
import shutil
import sys
import threading
import time
from pathlib import Path

from ..llm.client import ChatModel
from .dataset import Question
from .judge import judge_answer

FIELDS = {
    "judge": {"score": "judge_score", "reason": "judge_reason", "nugget_recall": "nugget_recall",
              "covered": "nuggets_covered", "attempts": "judge_attempts"},
    "judge2": {"score": "judge2_score", "reason": "judge2_reason", "nugget_recall": "nugget_recall2",
               "covered": "nuggets_covered2", "attempts": "judge2_attempts"},
}


def needs_rejudge(record: dict, mode: str, target: str = "judge") -> bool:
    if record.get("status") == "harness_error":   # the run crashed: no answer to grade (a missing value)
        return False
    if mode == "all":
        return True
    return record.get(FIELDS[target]["score"]) is None  # "failed": missing, unparseable or never judged


def _save(path: Path, records: list[dict]) -> None:
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    tmp.replace(path)


def rejudge(run_dir: str | Path, questions: dict[str, Question], judge_model: ChatModel,
            mode: str = "failed", conditions: list[str] | None = None, target: str = "judge",
            judge_name: str | None = None, workers: int = 1) -> dict:
    if target not in FIELDS:
        raise ValueError(f"target must be one of {list(FIELDS)}")
    fields = FIELDS[target]
    run_dir = Path(run_dir)
    path = run_dir / "records.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    todo = [i for i, r in enumerate(records)
            if needs_rejudge(r, mode, target) and (conditions is None or r["condition"] in conditions)]
    backup = path.with_name(f"records.jsonl.bak-{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.copyfile(path, backup)
    print(f"rejudging {len(todo)} of {len(records)} records (target={target}, mode={mode}, workers={workers}); "
          f"backup -> {backup.name}", file=sys.stderr, flush=True)
    lock = threading.Lock()
    state = {"next": 0, "done": 0, "still_failed": 0, "error": None}

    def work():
        while True:
            with lock:
                if state["error"] or state["next"] >= len(todo):
                    return
                i = todo[state["next"]]
                state["next"] += 1
            record = records[i]
            try:
                judgement = judge_answer(judge_model, questions[record["qid"]], record.get("answer") or "")
            except Exception as exc:  # rate limit, budget, network: stop cleanly, progress is saved
                with lock:
                    state["error"] = state["error"] or f"{type(exc).__name__}: {exc}"
                return
            with lock:
                record.update({fields[k]: judgement.get(k) for k in fields})
                if judge_name and target == "judge2":
                    record["judge2_model"] = judge_name
                state["still_failed"] += judgement.get("score") is None
                state["done"] += 1
                _save(path, records)
                print(f"[{state['done']}/{len(todo)}] {record['condition']} {record['qid']} "
                      f"{target}={judgement.get('score')} nuggets={judgement.get('nugget_recall')} "
                      f"attempts={judgement.get('attempts')}", file=sys.stderr, flush=True)

    threads = [threading.Thread(target=work, daemon=True) for _ in range(max(1, workers))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return {"rejudged": state["done"], "still_failed": state["still_failed"], "backup": str(backup),
            "target": target, "stopped": state["error"]}
