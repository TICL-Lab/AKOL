"""One scored session at a time on a machine (v2/DESIGN.md, confirmatory run:
"one session at a time, on a quiet machine"; EXPERIMENT_DESIGN §5: one lock,
no shared timing).

Every `akol trial` holds the machine's session lock (~/.akol/session.lock)
for its whole session, from before its study-budget check until its record is
written:

    serial                 exclusive: no other akol session runs on this
                           machine while it runs (the default for scored runs)
    screening, parallel    shared: several such sessions may run together,
                           but never beside a serial one. Their timings share
                           the machine, so they are screening data only, and
                           each trial.json says so (`concurrency.mode`).

What this covers: no two akol sessions overlap when one of them is serial, so
no other session's shell commands (its own builds and benchmarks) can disturb
a serial session's timings. That is the gap of OPEN_WORK item 13 for scored
data. What it does not cover: processes that are not akol sessions (the
operator must keep the machine quiet), and, in parallel screening, one
session's shell commands during another's timed repetitions (the judge lock,
~/.akol/judge.lock, covers only judge work; see harness README).

The lock is an flock on an open file: the kernel drops it when the process
ends, so a killed session never leaves a stale lock.
"""

from __future__ import annotations

import fcntl
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SESSION_LOCK = Path.home() / ".akol" / "session.lock"
SERIAL = "serial"
PARALLEL = "screening, parallel"
MODES = {SERIAL: fcntl.LOCK_EX, PARALLEL: fcntl.LOCK_SH}


class SessionBusy(Exception):
    """The session lock is held in a conflicting mode and the caller would not wait."""


@contextmanager
def session_slot(mode: str, *, wait: bool = True, lock_path: Path | None = None) -> Iterator[dict[str, Any]]:
    """Hold the machine's session lock in `mode` (SERIAL or PARALLEL).

    Yields what the trial records: the mode, whether it is fit for scored
    data, the lock file, and the seconds spent waiting for the lock. With
    `wait=False`, raise SessionBusy instead of waiting."""
    if mode not in MODES:
        raise ValueError(f"unknown session mode {mode!r}; use {SERIAL!r} or {PARALLEL!r}")
    path = lock_path or SESSION_LOCK
    path.parent.mkdir(parents=True, exist_ok=True)
    began = time.perf_counter()
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, MODES[mode] | fcntl.LOCK_NB)
        except BlockingIOError:
            if not wait:
                raise SessionBusy(f"another akol session holds {path} in a conflicting mode") from None
            print(f"akol: waiting for other akol session(s) on this machine to finish ({mode} needs "
                  f"{'the machine alone' if mode == SERIAL else 'no serial session running'}; lock {path})",
                  file=sys.stderr, flush=True)
            fcntl.flock(lock, MODES[mode])
        yield {
            "mode": mode,
            "scored": mode == SERIAL,
            "session_lock": str(path),
            "lock_wait_seconds": time.perf_counter() - began,
            "design": "v2/DESIGN.md: one session at a time, on a quiet machine (EXPERIMENT_DESIGN §5: one lock, no shared timing)",
        }
