"""Client-side pacing: a minimum interval between request starts, optionally shared via a file.

Cross-process safety: the next start slot is *reserved* while holding a short-lived lock
file (create-exclusive), then the lock is released and the caller sleeps until its slot.
Two processes therefore get slots ``min_interval`` apart instead of racing each other,
and nobody holds the lock while sleeping.

Thread safety: threads of one process first take an in-process lock for the same state file,
so parallel eval workers never race on the lock file itself. (On Windows, creating a file that
another thread is deleting fails with PermissionError rather than FileExistsError.)
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable


_THREAD_LOCKS: dict[str, threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


def _thread_lock(path: Path) -> threading.Lock:
    key = os.path.normcase(str(path.resolve()))
    with _THREAD_LOCKS_GUARD:
        return _THREAD_LOCKS.setdefault(key, threading.Lock())


@contextmanager
def file_lock(path: Path, timeout: float = 30.0, stale_after: float = 60.0):
    lock = path.with_suffix(path.suffix + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except (FileExistsError, PermissionError):  # PermissionError: Windows, lock file being deleted
            try:  # a crashed holder must not block everyone forever
                if time.time() - lock.stat().st_mtime > stale_after:
                    lock.unlink(missing_ok=True)
                    continue
            except (FileNotFoundError, PermissionError):  # lock vanished or is being deleted: retry shortly
                pass
            if time.monotonic() > deadline:
                raise TimeoutError(f"could not acquire pacing lock {lock}")
            time.sleep(0.05)
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


class Pacer:
    """Enforce ``min_interval`` seconds between request starts (per process, or shared via a file)."""

    def __init__(self, min_interval: float = 0.0, state_path: str | Path | None = None,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep):
        if min_interval < 0:
            raise ValueError("min_interval must be >= 0")
        self.min_interval = min_interval
        self.state_path = Path(state_path) if state_path else None
        self.clock, self.sleep = clock, sleep
        self._state = {"next_start": 0.0, "blocked_until": 0.0}
        self.save_failures = 0   # shared-state writes given up after retries (pacing continues in memory)

    @contextmanager
    def _locked_state(self):
        if not self.state_path:
            yield self._state
            return
        with _thread_lock(self.state_path), file_lock(self.state_path):
            state = dict(self._state)
            if self.state_path.is_file():
                try:
                    stored = json.loads(self.state_path.read_text(encoding="utf-8"))
                    state = {"next_start": float(stored.get("next_start", 0.0)),
                             "blocked_until": float(stored.get("blocked_until", 0.0))}
                except (ValueError, json.JSONDecodeError):
                    pass
            yield state
            self._state = state
            self._save(state)

    def _save(self, state: dict, attempts: int = 20) -> None:
        """Write the shared state atomically. On Windows the rename fails with PermissionError while
        another program (antivirus, search indexer) briefly has the file open: retry for about a
        second, then keep the in-memory state rather than fail the model call it was pacing."""
        tmp = self.state_path.with_suffix(".tmp")
        for attempt in range(attempts):
            try:
                tmp.write_text(json.dumps(state), encoding="utf-8")
                tmp.replace(self.state_path)
                return
            except PermissionError:
                if attempt + 1 < attempts:
                    self.sleep(0.05)
        self.save_failures += 1

    @property
    def blocked_until(self) -> float:
        return self._state["blocked_until"]

    def block_for(self, seconds: float) -> None:
        """Record a provider-imposed cooldown (e.g. after a rate-limit response)."""
        with self._locked_state() as state:
            state["blocked_until"] = max(state["blocked_until"], self.clock() + seconds)

    def wait_turn(self) -> float:
        """Reserve the next start slot, sleep until it, return seconds waited."""
        with self._locked_state() as state:
            now = self.clock()
            slot = max(now, state["next_start"], state["blocked_until"])
            state["next_start"] = slot + self.min_interval
        waited = slot - now
        if waited > 0:
            self.sleep(waited)
        return waited
