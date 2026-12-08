"""Run metadata: what produced a run folder, so a resume cannot silently mix versions.

``run_meta.json`` stores a fingerprint of everything that changes results (prompt version, model and
sampling settings, agent limits, baseline settings, judge model). Resuming into a folder whose
fingerprint differs is refused unless explicitly allowed. The API key is never part of it.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

from ..config import HarnessConfig
from ..prompts import PROMPT_VERSION


class MixedRunError(RuntimeError):
    pass


def fingerprint(config: HarnessConfig) -> dict:
    provider = config.provider
    judge = config.judge_provider or provider
    return {
        "prompt_version": PROMPT_VERSION,
        "model": provider.model, "base_url": provider.base_url, "temperature": provider.temperature,
        "max_output_tokens": provider.max_output_tokens, "extra_body": provider.extra_body,
        "agent": asdict(config.agent),
        "baseline": {"top_k": config.eval.baseline_top_k, "pack_tokens": config.eval.baseline_pack_tokens},
        "judge_model": judge.model,
        "second_judge_model": config.eval.second_judge_model,
        "prompt_overrides": dict(config.prompts),
    }


def _digest(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def check_and_record(out_dir: str | Path, config: HarnessConfig, conditions: list[str],
                     allow_mixed: bool = False) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "run_meta.json"
    current = fingerprint(config)
    digest = _digest(current)
    invocation = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "conditions": conditions, "digest": digest}
    if path.is_file():
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta["digest"] != digest:
            changed = sorted(k for k in current if current[k] != meta["fingerprint"].get(k))
            if not allow_mixed:
                raise MixedRunError(f"{out} was produced by a different configuration (changed: {', '.join(changed)}); "
                                    "use a new --out folder, or pass --allow-mixed to resume anyway")
            invocation["mixed"] = changed
    else:
        records = out / "records.jsonl"
        existing = sum(1 for line in records.read_text(encoding="utf-8").splitlines() if line.strip()) \
            if records.is_file() else 0
        meta = {"digest": digest, "fingerprint": current, "created": invocation["time"],
                "records_before_metadata": existing, "invocations": []}
    meta["invocations"].append(invocation)
    path.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return meta
