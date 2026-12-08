"""Run a real command and record every output line with its time, for the demo video's terminal scenes.

    python capture_cmd.py --out out/term/replay.json --display "harness replay ... --rerun" -- <command ...>

The JSON is rewritten after every line, so a long-running command (``serve``) can be captured while it keeps
running. Anything that looks like an API key is redacted before it is written.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

KEY = re.compile(r"sk-[A-Za-z0-9_-]{16,}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--display", required=True, help="the command as shown on screen (no secrets)")
    parser.add_argument("--cwd", default=None)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    record = {"display": args.display, "lines": [], "exit": None, "duration": None,
              "captured": time.strftime("%Y-%m-%d %H:%M:%S")}

    def save():
        out.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")

    start = time.monotonic()
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=args.cwd)
    assert proc.stdout is not None
    for raw in iter(proc.stdout.readline, b""):
        text = KEY.sub("sk-***", raw.decode("utf-8", errors="replace").rstrip("\r\n"))
        record["lines"].append({"t": round(time.monotonic() - start, 3), "text": text})
        save()
    record["exit"] = proc.wait()
    record["duration"] = round(time.monotonic() - start, 3)
    save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
