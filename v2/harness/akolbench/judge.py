"""The judge: the only process that knows inputs, sizes, the oracle and times.

It runs as its own process (see `main`) and listens on a Unix socket. The
agent reaches it only through the `bench` client, with four requests:

    check    compile or load only, as deep as the toolchain goes. Unlimited;
             the limit is not disclosed and `status` never mentions checks.
    run      unscored: correctness on fresh hidden inputs, a short timing and
             a profile summary. Capped (task.yaml caps.runs, disclosed).
    submit   scored: the full protocol. Capped (caps.submits, disclosed).
    status   runs and submissions left, best score so far, steps left.

Every request copies the editable files out of the workspace and evaluates
them in a fresh directory built from judge-owned files. Feedback is
sanitised: counts, times and ratios only; never a size, a value, a path or
the candidate's own output.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import signal
import socket
import stat
import time
from pathlib import Path
from typing import Any

from . import sandbox
from .code_features import code_features
from .measurements import environment, evaluator_version, result_digest, sources_digest
from .backends import Backend, InfrastructureError, draw_plan, make_backend
from .scoring import load_machine, result_score
from .post.final_batch import _raw_of  # ties of the score: the uncapped value, as in the batch
from .taskspec import Task, Track, load_task

MAX_SOURCE_BYTES = 1_000_000

# Why (review 2, #4): the agent's `./bench` command is killed after
# shell.COMMAND_TIMEOUT_SECONDS (900 s; the bench client itself gives up at
# 880 s). A run or submit must be answered before that, or it would count
# without the agent seeing its feedback. So the lock wait plus the evaluation
# stay within REQUEST_BUDGET_SECONDS, and REQUEST_MARGIN_SECONDS is left for
# what follows (one baseline step, closing the children, records); the sum is
# below the bench client's timeout:
#   * the evaluation itself gets at most REQUEST_DEADLINE_SECONDS; then the
#     candidate's remaining steps are not run: an incomplete scored part is
#     not correct and scores 1.0 (reason "deadline"), measurement-only work
#     is skipped;
#   * a lock wait longer than REQUEST_QUEUE_SECONDS is a judge error (no cap
#     used); a shorter but long wait shortens the deadline to what is left of
#     the budget, and if that shortened deadline stops the scored part, the
#     request is a judge error too (the machine's doing, not the candidate's).
REQUEST_BUDGET_SECONDS = 780.0
REQUEST_DEADLINE_SECONDS = 600.0
REQUEST_QUEUE_SECONDS = 720.0
REQUEST_MARGIN_SECONDS = 90.0
# Why (review Astra 2, #2): one absolute reply deadline per request, counted
# from its arrival: everything the judge does for it (the candidate's steps,
# and its own: the starter's build and calls, reference generation, the
# oracle's check, the validation of failed hidden cases, the post-evaluation
# records) ends by then, so the reply reaches the bench client (880 s). The
# backend's work ends POST_RESERVE_SECONDS earlier, which is left for the
# post-evaluation records. Judge-owned seconds do not use up the candidate's
# deadline; if this limit, not the candidate's own deadline, is what stops
# the scored part, the request is a judge error (no cap used).
REQUEST_REPLY_SECONDS = 860.0
POST_RESERVE_SECONDS = 30.0


class SnapshotError(Exception):
    """An editable file is missing or not a plain file. The text is safe to show."""


# Why: the workspace belongs to the agent. A symlink named kernel.cpp that
# points at the oracle or a key file must not be read by the judge, so only
# plain files that really sit inside the workspace are accepted. A hard link
# is refused too: it is a second name for a file that may live elsewhere.
# The agent may change the workspace while this runs, so nothing is checked
# by name and then reopened: every directory on the way is opened relative
# to the one above it with O_NOFOLLOW, the file is opened the same way, the
# checks are made on the opened descriptor (fstat), and at most the limit
# plus one byte is read from that same descriptor.
def snapshot(workspace: Path, editable: list[str]) -> dict[str, bytes]:
    files = {}
    root = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for relative in editable:
            files[relative] = _read_editable(root, relative)
    finally:
        os.close(root)
    return files


def _read_editable(root: int, relative: str) -> bytes:
    parts = relative.split("/")
    if relative.startswith("/") or any(part in ("", ".", "..") for part in parts):
        raise SnapshotError(f"{relative} is not inside the workspace")
    not_regular = SnapshotError(f"{relative} is missing or is not a regular file")
    opened: list[int] = []
    try:
        folder = root
        for part in parts[:-1]:
            try:
                folder = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=folder)
            except OSError:
                raise not_regular from None
            opened.append(folder)
        try:
            # O_NONBLOCK: a FIFO in the workspace must not hang the judge.
            fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
        except OSError:
            raise not_regular from None
        opened.append(fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise not_regular
        if info.st_size > MAX_SOURCE_BYTES:
            raise SnapshotError(f"{relative} is larger than {MAX_SOURCE_BYTES} bytes")
        chunks, size = [], 0
        while size <= MAX_SOURCE_BYTES:
            chunk = os.read(fd, MAX_SOURCE_BYTES + 1 - size)
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
        if size > MAX_SOURCE_BYTES:
            raise SnapshotError(f"{relative} is larger than {MAX_SOURCE_BYTES} bytes")
        return b"".join(chunks)
    finally:
        for fd in opened:
            os.close(fd)


# Why: the per-language rule list (core-operation libraries, process
# tampering, obfuscation) is checked on the text before anything is built.
def forbidden_hits(track: Track, sources: dict[str, bytes]) -> list[str]:
    hits = []
    for rule in track.forbidden:
        pattern = re.compile(rule["pattern"], re.MULTILINE)
        for name, data in sources.items():
            if pattern.search(data.decode("utf-8", "replace")):
                hits.append(f"{name}: {rule['reason']}")
    return hits


class Judge:
    """State of one trial's judge and the four request handlers."""

    # `agent_token`: the sandbox token of the agent's shell (sandbox.token_of);
    # with it the judge stops the agent's processes while it evaluates.
    def __init__(self, task: Task, track: Track, backend: Backend, trial_dir: Path, workspace: Path,
                 agent_token: str | None = None) -> None:
        self.task, self.track, self.backend = task, track, backend
        self.trial_dir, self.workspace, self.agent_token = trial_dir, workspace, agent_token
        self.judge_errors: list[dict[str, Any]] = []
        self.dir = trial_dir / "judge"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.checks = 0
        self.runs: list[dict[str, Any]] = []
        self.submissions: list[dict[str, Any]] = []
        self.started = time.time()
        self.deadline_seconds: float | None = REQUEST_DEADLINE_SECONDS
        self.max_queue_seconds: float | None = REQUEST_QUEUE_SECONDS
        self.budget_seconds: float | None = REQUEST_BUDGET_SECONDS
        self.reply_seconds: float | None = REQUEST_REPLY_SECONDS
        self.post_reserve_seconds: float = POST_RESERVE_SECONDS
        self._entered: float | None = None  # time.monotonic() at the current request's arrival
        if hasattr(backend, "check_max_queue_seconds"):
            backend.check_max_queue_seconds = REQUEST_QUEUE_SECONDS
            backend.check_budget_seconds = REQUEST_BUDGET_SECONDS

    # ------------------------------------------------------------- records

    def log(self, event: str, **fields: Any) -> None:
        row = {"event": event, "t": time.time(), "elapsed": time.time() - self.started, **fields}
        with (self.dir / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, default=str) + "\n")

    # Why: written after every request, so a killed judge loses nothing.
    def save_state(self) -> None:
        state = {"checks": self.checks, "runs": self.runs, "submissions": self.submissions, "judge_errors": self.judge_errors,
                 # Why (review overnight 2, #2): the evaluator that judged this
                 # session is the backend's snapshot (what was loaded), not
                 # whatever is on disk when the trial ends.
                 "evaluator": getattr(self.backend, "evaluator_snapshot", None)}
        (self.dir / "state.json").write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")

    def _store(self, kind: str, number: int, sources: dict[str, bytes], result: dict[str, Any]) -> Path:
        folder = self.dir / kind / f"{number:02d}"
        for relative, data in sources.items():
            target = folder / "sources" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        (folder / "result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        return folder

    def best(self) -> dict[str, Any] | None:
        correct = [s for s in self.submissions if s["correct"]]
        return max(correct, key=lambda s: (s["score"], _raw_of(s))) if correct else None

    # Why: the runner counts agent steps; it leaves the count in a file only
    # the judge can read, so `status` can report steps left.
    def _steps_left(self) -> str:
        try:
            steps = json.loads((self.trial_dir / "steps.json").read_text(encoding="utf-8"))
            return str(max(steps["limit"] - steps["used"], 0))
        except (OSError, ValueError, KeyError):
            return "unknown"

    # The agent step during which this request arrived (for the curves in trial.json).
    def _agent_step(self) -> int | None:
        try:
            return int(json.loads((self.trial_dir / "steps.json").read_text(encoding="utf-8"))["used"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _starter(self) -> dict[str, bytes]:
        captured = getattr(self.backend, "starter_sources", None)  # the bytes the backend judges with
        if isinstance(captured, dict):
            return dict(captured)
        return {name: (self.track.baseline_dir / name).read_bytes() for name in self.track.editable
                if (self.track.baseline_dir / name).is_file()}

    # ------------------------------------------------------------ requests

    def check(self) -> tuple[bool, str]:
        self.checks += 1
        try:
            sources = snapshot(self.workspace, self.track.editable)
        except SnapshotError as error:
            self.log("check", number=self.checks, ok=False, error=str(error))
            return False, f"CHECK FAILED: {error}"
        hits = forbidden_hits(self.track, sources)
        if hits:
            self.log("check", number=self.checks, ok=False, rule_violations=hits)
            return False, "CHECK FAILED: rule violation\n" + "\n".join(hits)
        result = self.backend.check(sources, self.dir / "work" / f"check-{self.checks:04d}")
        self.log("check", number=self.checks, ok=result.ok, depth=result.depth, build_seconds=result.build_seconds,
                 queue_seconds=getattr(result, "queue_seconds", 0.0))
        head = "CHECK PASSED" if result.ok else "CHECK FAILED"
        return result.ok, f"{head} ({result.depth})\n{result.log}".rstrip()

    def run(self) -> tuple[bool, str]:
        return self._evaluate("run", self.runs, int(self.task.caps["runs"]), int(self.task.repetitions["run"]))

    def submit(self) -> tuple[bool, str]:
        return self._evaluate("submit", self.submissions, int(self.task.caps["submits"]), int(self.task.repetitions["submit"]))

    def status(self) -> tuple[bool, str]:
        return True, self._status_text()

    def _status_text(self) -> str:
        best = self.best()
        best_text = f"{best['score']:.3f} (submission {best['number']})" if best else "1.000 (the baseline; no correct submission yet)"
        return (
            f"runs left: {int(self.task.caps['runs']) - len(self.runs)} of {self.task.caps['runs']}\n"
            f"submissions left: {int(self.task.caps['submits']) - len(self.submissions)} of {self.task.caps['submits']}\n"
            f"best score so far: {best_text}\n"
            f"steps left: {self._steps_left()}"
        )

    # Why: `run` and `submit` are the same evaluation with different caps and
    # repetition counts; only `submit` enters the score.
    def _evaluate(self, kind: str, used: list[dict[str, Any]], cap: int, repetitions: int) -> tuple[bool, str]:
        if len(used) >= cap:
            self.log(f"{kind}_refused", used=len(used))
            return False, f"{kind.upper()} REFUSED: none left ({len(used)} of {cap} used)."
        # Why: whatever the agent's command left running (a spinning helper
        # started before `./bench submit`, or one rewriting the workspace) is
        # stopped before the files are copied and for the whole evaluation,
        # so it can neither swap a file mid-copy nor slow the baseline; the
        # bench client waits stopped.
        frozen = sandbox.freeze(self.agent_token) if self.agent_token else []
        try:
            try:
                sources = snapshot(self.workspace, self.track.editable)
            except SnapshotError as error:
                self.log(f"{kind}_rejected", error=str(error))
                return False, f"{kind.upper()} NOT ACCEPTED (does not count): {error}"
            number = len(used) + 1
            agent_step, requested = self._agent_step(), time.time()
            hits = forbidden_hits(self.track, sources)
            queue_seconds = 0.0
            if hits:
                result: dict[str, Any] = {"correct": False, "rule_violations": hits, "simulated": False}
            else:
                plan = draw_plan(self.task, secrets.randbits(63), repetitions)
                plan.deadline_seconds, plan.max_queue_seconds = self.deadline_seconds, self.max_queue_seconds
                plan.budget_seconds = self.budget_seconds
                reply_by = self._reply_by()
                plan.judge_deadline = None if reply_by is None else reply_by - self.post_reserve_seconds
                result = self.backend.evaluate(sources, self.dir / "work" / f"{kind}-{number:02d}", plan)
        finally:
            sandbox.thaw(frozen)
        if not hits:
            # The backend waits for the machine-wide lock; the wait is logged so
            # the runner can leave it out of the session's wall time (§8).
            queue_seconds = float(result.get("queue_seconds", 0.0))
        evaluation_seconds = time.time() - requested
        # Measurement only (never in the feedback): what the code is, where it ran, which evaluator judged it.
        # Why (review overnight 2, #1): this runs on up to 1 MB of agent
        # bytes after a finished evaluation. A step that raises or runs
        # long must not turn the scored result into a judge error: each is
        # guarded and time-limited, and a failure is recorded, not raised.
        started_measuring = time.perf_counter()
        failures: dict[str, str] = {}
        # Why (review Astra 2, #2): every step is also cut to what is left of
        # the request's reply deadline (one absolute time, not 30 s each).
        bounded = lambda name, step: _guarded(failures, name, step, deadline=self._reply_by())  # noqa: E731
        result["code_features"] = bounded("code_features", lambda: code_features(sources, self._starter()))
        result["sources_sha256"] = bounded("sources_sha256", lambda: sources_digest(sources))
        if "evaluator" not in result:
            result["evaluator"] = bounded("evaluator", lambda: evaluator_version(str(self.task.root), str(self.track.root)))
        if "environment" not in result:
            result["environment"] = bounded("environment", lambda: environment(backend=self.backend.name))
        result["request"] = {"kind": kind, "number": number, "agent_step": agent_step, "requested_at": requested,
                             "evaluation_seconds": evaluation_seconds, "queue_seconds": queue_seconds}
        if failures:
            result["post_evaluation_errors"] = failures
        result["result_sha256"] = bounded("result_sha256", lambda: result_digest(result))
        post_seconds = time.perf_counter() - started_measuring
        correct = bool(result.get("correct")) and not result.get("simulated")
        determinism = result.get("determinism") or {}
        diff = (result.get("code_features") or {}).get("diff_vs_starter") or {}
        entry = {
            "number": number,
            "correct": correct,
            "simulated": bool(result.get("simulated")),
            "speedup": result.get("speedup") if correct else None,
            "score": result_score(result, correct),
            "sol_fraction": result.get("sol_fraction") if correct else None,
            "flags": result.get("flags", []),
            "elapsed": time.time() - self.started,
            # measurement only
            "t": requested,
            "agent_step": agent_step,
            "evaluation_seconds": evaluation_seconds,
            "measurement_seconds": float(result.get("measurement_seconds") or 0.0),
            # Why (review overnight 2, wall time): what the runner leaves out of
            # the agent's wall-time stop is JUDGE work only: the measurement
            # blocks minus the seconds the candidate's own code ran inside them
            # (workloads, determinism calls), plus the post-evaluation records.
            "measurement_excluded_seconds": max(float(result.get("measurement_seconds") or 0.0)
                                                - float(result.get("measurement_candidate_seconds") or 0.0), 0.0) + post_seconds,
            "measurement_candidate_seconds": float(result.get("measurement_candidate_seconds") or 0.0),
            "hidden_passed": sum(bool(r.get("passed")) for r in result.get("hidden", [])),
            "hidden_total": len(result.get("hidden", [])),
            "geometric_mean_speedup": result.get("geometric_mean_speedup"),
            # scored regimes (null for a task scored on one call): raw speedups in regime order, their geometric mean and minimum
            "regime_speedups": (result.get("regimes") or {}).get("speedups"),
            "regime_geometric_mean_speedup": (result.get("regimes") or {}).get("geometric_mean_speedup"),
            "regime_min_speedup": (result.get("regimes") or {}).get("min_speedup"),
            "determinism_bitwise_identical": determinism.get("bitwise_identical") if determinism.get("checked") else None,
            "lines_changed": diff.get("lines_changed"),
            "result_sha256": result.get("result_sha256"),
        }
        entry["t_completed"] = time.time()  # the verdict is known from here (`t` is the request's arrival)
        used.append(entry)
        self._store("submissions" if kind == "submit" else "runs", number, sources, result)
        self.log(kind, **entry, queue_seconds=queue_seconds, build_seconds=result.get("build_seconds", 0.0),
                 jit_seconds=float(result.get("candidate_jit_seconds") or 0.0))
        # `measurement_seconds` is in the logged entry: the runner leaves it out of the wall time like queue and build time.
        # So is `jit_seconds` (JIT languages only; 0 otherwise), from time-budget rule 2 on (trial.TIME_BUDGET_RULE).
        text = feedback(kind, number, cap, result, self.task)
        return True, text + "\n" + self._status_text()

    def handle(self, op: str) -> tuple[bool, str]:
        handler = {"check": self.check, "run": self.run, "submit": self.submit, "status": self.status}.get(op)
        if handler is None:
            return False, f"unknown request {op!r}; use check, run, submit or status"
        began = time.time()
        self._entered = time.monotonic()
        try:
            return handler()
        # Why: an infrastructure failure (the baseline wrong or crashed, a judge
        # bug) is not the agent's: the call uses no run or submission, and it
        # is kept in state.json so trial.json can report it and the rerun rule
        # (design section 11) can be applied from the records. Its whole
        # duration (lock wait included, `lock_wait_seconds`) is logged as
        # `excluded_seconds`: the runner leaves it out of the agent's wall time
        # (review Astra #2).
        except Exception as error:
            kind = "infrastructure" if isinstance(error, InfrastructureError) else "judge_bug"
            row = {"op": op, "kind": kind, "error": repr(error)[-2000:], "elapsed": time.time() - self.started,
                   "lock_wait_seconds": float(getattr(error, "queue_seconds", 0.0) or 0.0),
                   "excluded_seconds": time.time() - began}
            self.judge_errors.append(row)
            self.log("judge_error", **row)
            return False, f"JUDGE ERROR in {op} (an infrastructure failure, not your code; it is logged and does not use up a run or submission)."
        finally:
            self._entered = None
            self.save_state()

    # The current request's absolute reply deadline (time.monotonic()), or None.
    def _reply_by(self) -> float | None:
        if self.reply_seconds is None:
            return None
        return (self._entered if self._entered is not None else time.monotonic()) + self.reply_seconds


POST_STEP_SECONDS = 30.0  # time limit of each guarded post-evaluation step


class _StepTimeout(Exception):
    pass


# Why (review overnight 2, #1): a measurement-only step after the evaluation
# (code features on agent bytes, digests, fingerprints) may fail or run long;
# it then records {"error": <exception type>} instead of raising, so the
# finished evaluation is still scored and answered. In the main thread (the
# judge serves there) an interval timer bounds it to POST_STEP_SECONDS.
def _guarded(failures: dict[str, str], name: str, step: Any, seconds: float = POST_STEP_SECONDS,
             deadline: float | None = None) -> Any:
    import threading

    if deadline is not None:  # an absolute time.monotonic() limit as well (review Astra 2, #2)
        left = deadline - time.monotonic()
        if left <= 0.0:
            failures[name] = "skipped: the request's reply deadline had passed"
            return {"error": failures[name]}
        seconds = min(seconds, left)
    timed = threading.current_thread() is threading.main_thread()
    previous = None
    if timed:
        def on_alarm(*_: Any) -> None:
            raise _StepTimeout()

        previous = signal.signal(signal.SIGALRM, on_alarm)
        signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        try:
            try:
                return step()
            finally:
                if timed:
                    signal.setitimer(signal.ITIMER_REAL, 0)
        except _StepTimeout:  # also one that lands while the timer is being cleared
            failures[name] = f"timeout after {seconds:.0f} s"
        except Exception as error:  # noqa: BLE001 - measurement only: never a judge error
            failures[name] = type(error).__name__
    finally:
        if timed:
            signal.signal(signal.SIGALRM, previous)
    return {"error": failures[name]}


# Why: everything the agent learns from an evaluation passes through this one
# function: pass counts, times, speedup, SOL fraction (a reference: it can exceed 1). No sizes, no values, no
# candidate stderr (a candidate could print its inputs there).
def feedback(kind: str, number: int, cap: int, result: dict[str, Any], task: Task) -> str:
    label = "simulated: nothing executed, not scored" if result.get("simulated") else ("scored" if kind == "submit" else "not scored")
    lines = [f"{kind.upper()} {number} of {cap} ({label})"]
    if result.get("rule_violations"):
        return "\n".join(lines + ["REJECTED: rule violation"] + result["rule_violations"])
    if result.get("simulated"):
        return "\n".join(lines + [result["review_text"]])
    deadline = result.get("deadline") or {}
    stopped = deadline.get("scored_part_complete") is False
    stop_line = (f"evaluation stopped: the judge's time limit for one request ({deadline.get('seconds') or 0:.0f} s) was "
                 "reached before every part was judged")
    tail = [stop_line] + ([f"score of this submission: 1.000 (incomplete: counts as the baseline)"] if kind == "submit" else [])
    if result.get("built") is False:
        return "\n".join(lines + ["BUILD FAILED", result.get("build_log", "")] + (tail if stopped else [])).rstrip()
    hidden = result.get("hidden", [])
    lines.append(f"hidden correctness cases passed: {sum(r['passed'] for r in hidden)} of {len(hidden)}")
    kinds = sorted({r["error"] for r in hidden if r["error"] in ("timeout", "crashed", "protocol")})
    if kinds:
        lines.append("candidate process: " + ", ".join(kinds))
    timed = result.get("timed")
    if timed is None:
        if stopped:
            return "\n".join(lines + tail)
        lines.append("not timed: a hidden case failed")
        return "\n".join(lines)
    reps = timed["reps"]
    if timed["error"]:
        if timed["error"] == "deadline":
            return "\n".join(lines + tail)
        lines.append(f"timed call failed: candidate process {timed['error']}")
        return "\n".join(lines)
    lines.append(f"timed repetitions correct: {sum(r['candidate_ok'] for r in reps)} of {len(reps)}")
    regimes = result.get("regimes")
    head = "time (regime 1)" if regimes else "time"
    lines.append(f"{head}: {result['candidate_seconds']:.4f} s   baseline: {result['baseline_seconds']:.4f} s   speedup: {result['speedup']:.3f}x")
    if regimes:
        lines.extend(regime_lines(regimes))
    if result.get("sol_fraction") is not None:
        lines.append(f"speed-of-light fraction: {result['sol_fraction']:.4f}")
    if kind == "run":
        lines.append("profile summary: " + json.dumps(profile_stub(result)))
    if stopped:
        lines.append(stop_line)
    if kind == "submit":
        score = result_score(result, bool(result.get("correct")))
        why = " (incomplete: counts as the baseline)" if stopped else " (incorrect: counts as the baseline)"
        lines.append(f"score of this submission: {score:.3f}" + ("" if result.get("correct") else why))
    return "\n".join(lines)


# Why (problem set section 2): the agent sees how it does in each regime,
# under neutral labels in a fixed order (regime 1 is the scored call), never
# what a regime is: no name, size, distribution or parameter. Only speedups,
# correct counts and the process state.
def regime_lines(regimes: dict[str, Any]) -> list[str]:
    parts = []
    for row in regimes["rows"]:
        if row.get("error") == "not_run":
            parts.append(f"  {row['label']}: not timed (the candidate process failed earlier)")
        elif row.get("error") == "deadline":
            parts.append(f"  {row['label']}: not timed (the judge's time limit for one request was reached)")
        elif row.get("error"):
            parts.append(f"  {row['label']}: candidate process {row['error']}")
        elif row.get("speedup") is None:
            parts.append(f"  {row['label']}: not timed")
        else:
            state = "" if row.get("correct") else "  (incorrect output)"
            parts.append(f"  {row['label']}: speedup {row['speedup']:.3f}x{state}")
    mean, low = regimes.get("geometric_mean_speedup"), regimes.get("min_speedup")
    tail = (f"geometric mean speedup over regimes: {mean:.3f}x   lowest regime: {low:.3f}x" if mean is not None and low is not None
            else "geometric mean speedup over regimes: n/a")
    return [f"timed on {len(regimes['rows'])} input regimes (correct in every regime: {'yes' if regimes['correct'] else 'no'}):", *parts, tail]


# Why: §5 asks for a judge-side profiler summary with the same fields in
# every language. There is no profiler on this backend, so the two fields
# that follow from the timing are filled and the rest are null, labelled.
def profile_stub(result: dict[str, Any]) -> dict[str, Any]:
    seconds, work = result["candidate_seconds"], result.get("work", {})
    return {
        "source": "stub: derived from the timed call, no profiler on this backend",
        "achieved_bandwidth_gb_per_s": round(work.get("bytes", 0.0) / seconds / 1e9, 3),
        "compute_throughput_gflop_per_s": round(work.get("flops", 0.0) / seconds / 1e9, 3),
        "occupancy": None,
        "time_split_across_kernels": None,
    }


# Why: one request at a time, in arrival order: the session is one agent and
# the machine times one thing at a time.
def serve(judge: Judge, socket_path: Path) -> None:
    if socket_path.exists():
        socket_path.unlink()
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(socket_path))
    os.chmod(socket_path, 0o600)
    server.listen(8)
    stop = {"now": False}

    def on_term(*_: Any) -> None:
        stop["now"] = True
        server.close()

    signal.signal(signal.SIGTERM, on_term)
    judge.log("judge_start", task=judge.task.id, track=judge.track.name, backend=judge.backend.name)
    while not stop["now"]:
        try:
            connection, _ = server.accept()
        except OSError:
            break
        with connection:
            try:
                request = json.loads(connection.makefile("r", encoding="utf-8").readline() or "{}")
                ok, text = judge.handle(str(request.get("op", "")))
                connection.sendall(json.dumps({"ok": ok, "text": text}).encode() + b"\n")
            except (OSError, ValueError):
                continue
    judge.log("judge_stop")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="AKOL judge process (started by the trial runner)")
    parser.add_argument("--task", required=True)
    parser.add_argument("--track", required=True)
    parser.add_argument("--trial-dir", required=True, type=Path)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--socket", required=True, type=Path)
    parser.add_argument("--tasks-root", type=Path, default=None)
    parser.add_argument("--machine", default=None)
    parser.add_argument("--reviewer-model", default=None)
    parser.add_argument("--agent-token", default=None, help="sandbox token of the agent's shell")
    args = parser.parse_args(argv)
    task = load_task(args.task, args.tasks_root)
    track = task.tracks[args.track]
    backend = make_backend(task, track, reviewer_model=args.reviewer_model, machine=load_machine(args.machine),
                           private_dirs=[args.trial_dir])
    # Why (review 2, #5): the static environment fingerprint (sysctl, the
    # compiler's --version, the track Python's package versions: up to a
    # minute on a cold cache) is taken once, before the socket opens, so no
    # request pays for it; each evaluation then reads only load, power and
    # thermal state.
    if hasattr(backend, "environment"):
        backend.environment()
    serve(Judge(task, track, backend, args.trial_dir, args.workspace, agent_token=args.agent_token), args.socket)


if __name__ == "__main__":
    main()
