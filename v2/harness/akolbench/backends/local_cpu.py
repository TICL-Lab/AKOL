"""Backend that really builds and executes a candidate on this machine.

Used for the cpu-* tracks (the stand-ins that exercise the whole loop without
a GPU). Each evaluation:

  1. writes a clean tree (baseline files + judge glue + runtime driver, from
     the bytes read once when the backend started) and the submitted editable
     files into a fresh directory, and builds it inside the candidate sandbox;
  2. runs the hidden correctness cases (sizes the agent never learns);
  3. times baseline and candidate on the timed size: both processes are
     loaded and warmed first, then each repetition draws fresh inputs, gives
     the same inputs to both, and runs the two in random order. Only the
     process being timed runs; the other is stopped.
  3b. when the plan has scored regimes (task.yaml `scored_regimes`), times
     each of them with the same protocol, the scored call at a random place
     among them; they
     are part of the score and of `correct` (a baseline failure there is a
     judge error, as in the scored call);
  4. measurement only, after the scored timing (never scored, never shown,
     never a judge error: every step catches its own failures and records
     them in `measurement_errors`): the extra workload sizes of task.yaml
     with the same protocol; the baseline's own error on the hidden cases;
     and a determinism check (a fresh case at the last hidden case's sizes,
     called twice in the candidate process and once in a new one, plus the
     hidden case's own inputs once more). Their wall time is returned as
     `measurement_seconds`, the candidate's share of it as
     `measurement_candidate_seconds`.

A failure of the judge's own side (the baseline does not build, crashes or
is wrong; the oracle's check breaks its return contract) raises
InfrastructureError: it is never scored against the agent. A hidden case the
candidate gets wrong counts only if the baseline passes it (the baseline is
run on it, `_validate_baseline`); otherwise it is a judge error too.

Files the judge writes for a child (the manifests) go into a judge-owned
directory per child (`io`, `baseline_io`, `exact_io`, `repeat_io`), readable
but not writable by it. Each manifest folder has a random name (review
Astra #3), so a path says nothing about the phase. The child can still tell
phases apart by the command sequence and by counting (review overnight 2,
#4): a hidden case is `load, go`; a timed size is `load, warmup, empty x20,
go...`; the exact-family repeat is a second `go` without a `load`; the
determinism probe is three `load, go` after everything else. The scored
call (regime 1) is timed at a random place among the scored regimes (review
Astra 2, §2.3), not always first. The exact-family rule therefore does not rely on the
repeat being unrecognisable: it also runs the inputs in a fresh process.
The judge never opens a name inside a candidate-writable directory (scratch,
or the tree the build wrote), so a link planted there redirects nothing.

Both `check` and `evaluate` hold the machine-wide lock (~/.akol/judge.lock):
no build of one trial overlaps a timed repetition of another. The agent's own
shell commands (a local build or benchmark) are not under the lock; for
scored data run one live CPU trial per machine, which `akol trial` enforces by
default with the session lock (session_lock.py; README).
"""

from __future__ import annotations

import fcntl
import secrets
import shlex
import shutil
import signal
import statistics
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .. import sandbox
from ..measurements import (TIMER, _tree_files, bitwise_diff, case_errors, environment, evaluator_version, geometric_mean,
                            hash_bytes, sample_stats)
from ..scoring import regime_score
from ..oracle_api import is_exact_family, load_oracle, make_case, verdict
from ..protocol import CandidateError, Child
from ..scoring import sol_reference, sol_work
from ..taskspec import V2_ROOT, Task, Track
from . import CheckResult, InfrastructureError, Plan, streams

RUNTIME_DIR = Path(__file__).resolve().parent.parent / "runtime"
RUNTIME_FILES = {"cpp": ["akol_driver.hpp", "akol_driver.cpp"], "python": ["akol_pydriver.py"]}
BUILD_TIMEOUT = 300.0
MACHINE_LOCK = Path.home() / ".akol" / "judge.lock"
# A candidate's own `empty` round trip may exceed the baseline child's by this
# much (or by 10 SD, whichever is larger) before it is flagged.
OVERHEAD_SLACK_SECONDS = 0.0005
# CPU time the stopped child may show during the other's interval (clock grain).
IDLE_CPU_SLACK_SECONDS = 0.001
# Languages whose kernels compile at run time (a JIT). For these, each
# candidate process's first `load` reply and first kernel call are reported as
# `candidate_jit_seconds`, which the runner leaves out of the agent's
# wall-time stop (EXPERIMENT_DESIGN §8, "and so is build or JIT time"). It is an
# upper bound: it also holds the interpreter start and one execution of the
# kernel. Ahead-of-time languages (C++) report 0: their build is already
# `build_seconds`.
JIT_LANGUAGES = frozenset({"Python", "Julia", "Triton"})


class LocalCpuBackend:
    name = "local-cpu"

    def __init__(self, task: Task, track: Track, *, machine: dict | None = None, private_dirs: list[Path] | None = None) -> None:
        self.task, self.track, self.machine = task, track, machine
        # Directories no candidate may read: the tasks (oracles, hidden-size
        # ranges), the harness, and whatever the caller adds (trial records).
        self.private = [task.root.parent, V2_ROOT, *(private_dirs or [])]
        self.oracle = load_oracle(task)
        # Why (review Astra #8): the oracle (and this code) is imported once,
        # here; the evaluator identity recorded on every result is the one
        # taken now, with what was loaded. A later edit on disk is detected
        # per evaluation and flagged (`evaluator_changed_since_start`).
        # Why (review Astra 2, #1): the judged inputs (the track folder: starter,
        # glue, track.yaml; and the runtime driver) are read ONCE, here, and
        # every tree is built from these bytes. An edit on disk during the
        # session can then no longer reach a build; it is still detected and
        # flagged per evaluation. The track digest of the snapshot is computed
        # from exactly these bytes, and the runtime bytes are read again after
        # the snapshot: an edit while the backend starts is refused.
        self.track_files, self.runtime_files, self.evaluator_snapshot = self._capture_inputs()
        self.starter_sources = {name: self.track_files[f"baseline/{name}"] for name in track.editable
                                if f"baseline/{name}" in self.track_files}
        self.judged_inputs_sha256 = hash_bytes({**self.track_files, **{f"runtime/{k}": v for k, v in self.runtime_files.items()}},
                                               track.root)
        self.python_env = (V2_ROOT / track.python_env) if track.python_env else None
        self.toolchain = sandbox.toolchain_dirs(self.python_env)
        self.timeout = float(task.caps.get("call_seconds", 120))
        self._measure_seconds = 0.0
        self._measure_depth = 0
        # Candidate children of the current evaluation, and the seconds their
        # code ran inside measurement-only blocks (review overnight 2).
        self._candidates: list[Child] = []
        self._measure_candidate_seconds = 0.0
        self._deadline: float | None = None  # time.monotonic() value; None = no limit
        self._deadline_stage: str | None = None
        # The judge sets these: a `check` waits at most this long for the
        # lock, and its build and load check share what is left of the budget.
        self.check_max_queue_seconds: float | None = None
        self.check_budget_seconds: float | None = None
        # The request's absolute limit for all work (Plan.judge_deadline), the
        # seconds of judge-owned work so far in this evaluation (they extend
        # the candidate's deadline), and whether that limit, not the
        # candidate's own deadline, is what stopped a candidate step.
        self._judge_deadline: float | None = None
        self._judge_seconds = 0.0
        self._judge_depth = 0
        self._deadline_capped = False

    def _capture_inputs(self) -> tuple[dict[str, bytes], dict[str, bytes], dict[str, Any]]:
        root = self.track.root
        for _ in range(3):
            paths = _tree_files(root)
            track_files = {str(p.relative_to(root)): p.read_bytes() for p in paths}
            self.track_modes = {str(p.relative_to(root)): p.stat().st_mode & 0o777 for p in paths}
            runtime = {name: (RUNTIME_DIR / name).read_bytes() for name in RUNTIME_FILES.get(self.track.runtime or "", [])}
            snapshot = evaluator_version(str(self.task.root), str(root))
            again = {name: (RUNTIME_DIR / name).read_bytes() for name in runtime}
            if snapshot["track_sha256"] == hash_bytes(track_files, root) and again == runtime:
                return track_files, runtime, snapshot
        raise RuntimeError("the track or runtime files changed while the judge was starting; start it again")
    # Why (review 2, #5): measurement-only blocks nest (a workload's timing
    # computes error profiles inside the workload block); only the outermost
    # block adds its wall time, so nothing is counted twice.
    # Why (review overnight 2, wall time): the block's wall time is left out
    # of the agent's wall-time stop only for the judge's share; the seconds
    # candidate children spent answering requests inside it (workloads,
    # determinism calls, a fresh process's start) are counted separately
    # (`measurement_candidate_seconds`) and stay in the agent's active time,
    # so a kernel slow only at the measurement sizes cannot widen the stop.
    def _candidate_busy(self) -> float:
        return sum(float(getattr(child, "busy_seconds", 0.0) or 0.0) for child in self._candidates)

    def _candidate_jit_seconds(self) -> float:
        if self.track.language not in JIT_LANGUAGES:
            return 0.0
        return sum(float(getattr(child, "first_load_seconds", None) or 0.0)
                   + float(getattr(child, "first_kernel_seconds", None) or 0.0) for child in self._candidates)

    @contextmanager
    def _measuring(self) -> Iterator[None]:
        self._measure_depth += 1
        started = time.perf_counter()
        busy = self._candidate_busy() if self._measure_depth == 1 else 0.0
        try:
            yield
        finally:
            self._measure_depth -= 1
            if self._measure_depth == 0:
                self._measure_seconds += time.perf_counter() - started
                self._measure_candidate_seconds += self._candidate_busy() - busy

    # ------------------------------------------------- the request deadline

    # Why (review 2, #4): a judge request must be answered before the agent's
    # bench command is killed, or a submission would count unseen. The
    # deadline bounds every step of the CANDIDATE (its build, load, calls);
    # the judge-owned baseline keeps its full timeout, so the deadline never
    # turns into a judge error. Once it has passed, the next candidate step
    # fails at once with kind "deadline".
    # Why (review Astra 2, #2): the candidate's deadline is its own budget,
    # so the seconds of judge-owned work in this evaluation (the starter's
    # build and calls, reference generation, the oracle's check) move it
    # later; but never past the request's absolute limit (`_judge_deadline`).
    def _current_deadline(self) -> float | None:
        if self._deadline is None:
            return self._judge_deadline
        own = self._deadline + self._judge_seconds
        return own if self._judge_deadline is None else min(own, self._judge_deadline)

    def _capped(self) -> bool:
        return (self._judge_deadline is not None
                and (self._deadline is None or self._deadline + self._judge_seconds > self._judge_deadline))

    def _remaining(self) -> float | None:
        deadline = self._current_deadline()
        return None if deadline is None else deadline - time.monotonic()

    def _expired(self) -> bool:
        remaining = self._remaining()
        return remaining is not None and remaining <= 0.0

    def _cand_timeout(self) -> float:
        remaining = self._remaining()
        if remaining is None:
            return self.timeout
        if remaining <= 0.0:
            raise CandidateError("deadline")
        return min(self.timeout, remaining)

    # Records the first stage the deadline stopped, and whether the request's
    # absolute limit (judge-owned work), not the candidate's own budget, did.
    def _mark_deadline(self, stage: str) -> None:
        if self._deadline_stage is None:
            self._deadline_stage = stage
            self._deadline_capped = self._capped()

    # A candidate step that timed out because the deadline cut its timeout
    # short is a "deadline", not the candidate's "timeout".
    def _kind(self, error: CandidateError, stage: str) -> str:
        kind = "deadline" if error.kind == "deadline" or (error.kind == "timeout" and self._expired()) else error.kind
        if kind == "deadline":
            self._mark_deadline(stage)
        return kind

    # Judge-owned work: its seconds extend the candidate's deadline (nesting
    # counts once).
    @contextmanager
    def _judge_owned(self) -> Iterator[None]:
        self._judge_depth += 1
        started = time.monotonic()
        try:
            yield
        finally:
            self._judge_depth -= 1
            if self._judge_depth == 0:
                self._judge_seconds += time.monotonic() - started

    def _judge_late(self) -> InfrastructureError:
        return InfrastructureError("the judge's own work (the starter, the reference or the oracle's check) did not "
                                   "finish within the request's time limit")

    # The timeout of one judge-owned step: its own limit, cut to what is left
    # of the request's absolute limit; none left is a judge error.
    def _judge_timeout(self, limit: float | None = None) -> float:
        limit = self.timeout if limit is None else limit
        if self._judge_deadline is None:
            return limit
        left = self._judge_deadline - time.monotonic()
        if left <= 0.0:
            raise self._judge_late()
        return min(limit, left)

    # An in-process oracle call (sample + reference, the check hook): judge
    # work, interrupted when the request's absolute limit passes (in the
    # main thread: an interval timer; elsewhere checked after the call).
    def _oracle_call(self, step: Any) -> Any:
        with self._judge_owned():
            if self._judge_deadline is None:
                return step()
            seconds = self._judge_timeout(float("inf"))
            if threading.current_thread() is not threading.main_thread():
                found = step()
                if time.monotonic() > self._judge_deadline:
                    raise self._judge_late()
                return found

            def on_alarm(*_: Any) -> None:
                raise _JudgeLate()

            previous = signal.signal(signal.SIGALRM, on_alarm)
            signal.setitimer(signal.ITIMER_REAL, max(seconds, 0.001))
            try:
                try:
                    return step()
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
            except _JudgeLate:
                raise self._judge_late() from None
            finally:
                signal.signal(signal.SIGALRM, previous)

    def _make_case(self, rng: np.random.Generator, sizes: dict[str, int], **kwargs: Any) -> Any:
        return self._oracle_call(lambda: make_case(self.oracle, rng, sizes, **kwargs))

    # Why: one rule for every verdict of this backend: the oracle's own
    # `check` when it defines one, else rtol/atol (oracle_api.verdict).
    def _verdict(self, case: Any, outputs: dict[str, np.ndarray]) -> tuple[bool, dict[str, Any] | None]:
        return self._oracle_call(lambda: verdict(self.oracle, case, outputs, self.task.rtol, self.task.atol))

    def environment(self) -> dict[str, Any]:
        scratch = Path("/nonexistent")
        return environment(build_command=self._command(self.track.build) if self.track.build else None,
                           search_path=self._env(scratch).get("PATH"),
                           track_python=str(self.python_env / "bin" / "python") if self.python_env else None,
                           backend=self.name, machine_file=self.machine)

    # ------------------------------------------------------------ building

    @staticmethod
    @contextmanager
    def machine_lock(max_wait: float | None = None) -> Iterator[float]:
        """Hold the machine-wide judge lock; yields the seconds spent waiting for it.

        With `max_wait`, give up after that many seconds (InfrastructureError:
        the request is not the agent's fault and uses no cap)."""
        MACHINE_LOCK.parent.mkdir(parents=True, exist_ok=True)
        waited = time.perf_counter()
        with MACHINE_LOCK.open("a") as lock:
            if max_wait is None:
                fcntl.flock(lock, fcntl.LOCK_EX)
            elif not _flock_within(lock, max_wait):
                error = InfrastructureError(
                    f"the machine was busy: another evaluation held the judge lock for more than {max_wait:.0f} s")
                error.queue_seconds = time.perf_counter() - waited  # type: ignore[attr-defined]
                raise error
            yield time.perf_counter() - waited

    def _command(self, template: str) -> str:
        python = str(self.python_env / "bin" / "python") if self.python_env else "python3"
        return template.replace("{python}", python)

    def _env(self, scratch: Path) -> dict[str, str]:
        prefix = [self.python_env / "bin"] if self.python_env else []
        return sandbox.clean_env(home=scratch, tmp=scratch, path_prefix=prefix, extra={"NUMBA_CACHE_DIR": str(scratch)})

    # Why: the tree is rebuilt from judge-owned files on every call; only the
    # files listed as editable come from the agent, so editing anything else
    # in the workspace changes nothing.
    # Why (review Astra 2, #1): from the bytes captured when the backend
    # started, never from the files on disk now: starter, then glue on top,
    # then the runtime driver, then the submitted editable files (the order
    # the folders were copied in before).
    def _make_tree(self, sources: dict[str, bytes], tree: Path) -> None:
        tree.mkdir(parents=True)
        for folder in ("baseline/", "judge/"):
            for name, data in sorted(self.track_files.items()):
                if name.startswith(folder):
                    _write(tree / name[len(folder):], data, self.track_modes.get(name))
        for name, data in self.runtime_files.items():
            _write(tree / name, data, None)
        for relative in self.track.editable:
            _write(tree / relative, sources[relative], None)

    # Why: compilers and module imports can read files (#include, open), so
    # the build runs inside the same sandbox as the candidate itself. The load
    # check imports the candidate's module, which runs its code: it gets the
    # run profile (no fork, tree read-only), not the build profile.
    def _build(self, tree: Path, scratch: Path, timeout: float = BUILD_TIMEOUT,
               deadline: float | None = None) -> tuple[bool, str, float]:
        scratch.mkdir(parents=True, exist_ok=True)
        log, start = "", time.perf_counter()
        for template, build in ((self.track.build, True), (self.track.load_check, False)):
            if not template:
                continue
            step_timeout = timeout  # each step gets what is left of an absolute deadline, not a fresh copy
            if deadline is not None:
                step_timeout = min(timeout, max(deadline - time.monotonic(), 0.001))
            profile = sandbox.candidate_profile(tree=tree, scratch=scratch, toolchain=self.toolchain, build=build, private=self._private(tree))
            argv = ["/bin/sh", "-c", self._command(template)] if build else shlex.split(self._command(template))
            done = sandbox.run(profile, argv, cwd=tree, env=self._env(scratch), timeout=step_timeout)
            log += done.stdout
            if done.returncode != 0:
                return False, _hide(log, tree, scratch), time.perf_counter() - start
        return True, _hide(log, tree, scratch), time.perf_counter() - start

    # Why: call directories of other evaluations (other candidates' sources
    # in a final batch) sit next to this one; deny the whole parent, and the
    # profile then re-allows this call's own tree and scratch.
    def _private(self, tree: Path) -> list[Path]:
        return [*self.private, tree.parent.parent]

    # Why: a build loads every core it can get; under the machine lock it
    # cannot overlap another trial's timed repetition. The wait is returned
    # so the runner leaves it out of the agent's wall time, like an
    # evaluation's queue wait.
    def check(self, sources: dict[str, bytes], call_dir: Path) -> CheckResult:
        tree, scratch = call_dir / "tree", call_dir / "scratch"
        with self.machine_lock(self.check_max_queue_seconds) as queue_seconds:
            try:
                self._make_tree(sources, tree)
                budget = self.check_budget_seconds
                timeout = BUILD_TIMEOUT if budget is None else max(min(BUILD_TIMEOUT, budget - queue_seconds), 1.0)
                deadline = None if budget is None else time.monotonic() + timeout
                ok, log, seconds = self._build(tree, scratch, timeout, deadline)
            finally:
                shutil.rmtree(tree, ignore_errors=True)
                shutil.rmtree(scratch, ignore_errors=True)
        return CheckResult(ok=ok, log=log, depth=f"build + load ({self.track.language})", build_seconds=seconds,
                           queue_seconds=queue_seconds)

    # ---------------------------------------------------------- evaluating

    # `io` is the judge-owned directory of this child's manifests: readable,
    # not writable, for it.
    # A candidate child carries the request deadline (every wait of it ends
    # by then); the judge-owned baseline child keeps its own timeouts.
    def _child(self, tree: Path, scratch: Path, io: Path, *, candidate: bool = True) -> Child:
        io.mkdir(exist_ok=True)
        profile = sandbox.candidate_profile(tree=tree, scratch=scratch, toolchain=self.toolchain, build=False,
                                            private=self._private(tree), read_only=[io])
        child = Child(run_command=self._command(self.track.run), tree=tree, profile=profile, env=self._env(scratch))
        if candidate:
            child.deadline_source = self._current_deadline
            self._candidates.append(child)
        return child

    # Why (review Astra #3): a manifest folder's name reaches the child (the
    # `load` command names it), so it says nothing: a random name per folder.
    @staticmethod
    def _folder(io: Path) -> Path:
        folder = io / secrets.token_hex(8)
        folder.mkdir()
        return folder

    # `keep` collects, for the measurements after the scored part, the cases
    # (inputs + reference) and the candidate's output of the determinism case.
    # `spawn_exact` gives the exact-family repeat its own fresh candidate
    # process (and that process's io directory); see below.
    def _hidden(self, child: Child, io: Path, plan: Plan, rngs: dict[str, np.random.Generator],
                keep: dict[str, Any] | None = None, spawn_exact: Any = None) -> list[dict[str, Any]]:
        keep = keep if keep is not None else {}
        keep.setdefault("cases", [])
        rows = []
        for index, sizes in enumerate(plan.hidden_sizes):
            case = self._make_case(rngs["hidden_inputs"], sizes)
            keep["cases"].append(case)
            folder = self._folder(io)
            row: dict[str, Any] = {"sizes": sizes, "params": _scalars(case.params), "passed": False, "error": None}
            try:
                child.load(case, folder, self._cand_timeout())
                seconds, outputs, stable, _ = child.timed_call(case, rngs["slices"], self._cand_timeout())
                ok, details = self._verdict(case, outputs)
                if details is not None:
                    row["check_details"] = details
                # Why (review Astra #6): `passed` is set only after every
                # required check has finished; a repeat that fails or raises
                # leaves the case failed.
                passed = bool(stable and ok)
                if not passed:
                    row["error"] = "unstable" if not stable else "wrong"
                else:
                    try:
                        exact = is_exact_family(self.oracle, case, details)
                    except Exception as error:  # the judge's own marker is broken: not the candidate's fault
                        raise InfrastructureError(f"the oracle's exact_family marker raised: {type(error).__name__}") from None
                    if exact:
                        # Exact family: the same inputs again must give the same
                        # bits; a difference fails the case (PROBLEM_SET 4.5).
                        # Why two repeats (review overnight 2, #3): a repeat in
                        # the same process can be answered from memory (the
                        # kernel keeps or hashes its last inputs and replays
                        # its output), so the inputs also go to a FRESH
                        # candidate process with its own scratch, which never
                        # saw them; and a fresh process alone would miss a
                        # difference that grows call by call within a process.
                        # Both must be bit-identical to the hidden call.
                        _, repeat, _, _ = child.timed_call(case, rngs["extra_slices"], self._cand_timeout())
                        same = bitwise_diff(outputs, repeat)
                        record: dict[str, Any] = {"same_process": same}
                        identical = bool(same["bitwise_identical"])
                        if spawn_exact is not None:
                            other, other_io = spawn_exact()
                            child.pause()
                            other.resume()
                            try:
                                other.load(case, self._folder(other_io), self._cand_timeout())
                                _, fresh, _, _ = other.timed_call(case, rngs["extra_slices"], self._cand_timeout())
                            finally:
                                other.pause()
                                child.resume()
                            record["new_process"] = bitwise_diff(outputs, fresh)
                            identical = identical and bool(record["new_process"]["bitwise_identical"])
                        record["bitwise_identical"] = identical
                        for key in ("differing_elements", "max_abs_difference"):
                            values = [d.get(key) for d in (record.get("same_process"), record.get("new_process"))
                                      if d is not None and isinstance(d.get(key), (int, float))]
                            record[key] = max(values) if values else None
                        row["exact_family_repeat"] = record
                        if not identical:
                            passed = False
                            row["error"] = "nondeterministic"
                row["passed"] = passed
                with self._measuring():
                    row.update(stable=stable, raw_seconds=seconds, rtol=self.task.rtol, atol=self.task.atol)
                    row["errors"] = _safely(lambda: case_errors(case, outputs, self.task.rtol, self.task.atol))
                    if index == len(plan.hidden_sizes) - 1:
                        keep["determinism_outputs"] = outputs
            except CandidateError as error:
                row["error"] = self._kind(error, "hidden")
                rows.append(row)
                break  # the child is gone; the remaining cases count as failed
            rows.append(row)
        while len(rows) < len(plan.hidden_sizes):
            rows.append({"sizes": plan.hidden_sizes[len(rows)], "passed": False, "error": "not_run"})
        return rows

    # The baseline on the hidden cases the candidate failed (in a judge-owned
    # child, its own timeouts): it must pass every one of them.
    def _validate_baseline(self, base: Child, io: Path, cases: list[Any], indices: list[int],
                           rngs: dict[str, np.random.Generator], rows: list[dict[str, Any]]) -> None:
        # Why (review Astra 2, #2): judge work: every step ends by the
        # request's absolute limit (a judge error after it, no cap used), and
        # its seconds do not use up the candidate's deadline.
        with self._judge_owned():
            try:
                base.resume()
                for index in indices:
                    case = cases[index]
                    base.load(case, self._folder(io), self._judge_timeout())
                    _, outputs, stable, _ = base.timed_call(case, rngs["extra_slices"], self._judge_timeout())
                    ok, details = self._verdict(case, outputs)
                    if details is not None:
                        rows[index]["baseline_check_details"] = details
                    if not (stable and ok):
                        raise InfrastructureError(f"{_baseline_rejected(details)} on hidden case {index} (a judge or oracle bug)")
                    rows[index]["baseline_validated"] = True
            except CandidateError as error:
                if self._judge_deadline is not None and time.monotonic() >= self._judge_deadline:
                    raise self._judge_late() from None
                raise InfrastructureError(f"the baseline process failed on hidden case: {error.kind}") from None
            finally:
                base.pause()

    # Why: both children are set up on the timed size (so no page fault or
    # JIT falls inside an interval) and each is stopped as soon as it is ready.
    # A baseline failure here is the judge's, not the candidate's.
    def _setup_timed(self, label: str, child: Child, io: Path, case: Any) -> dict[str, Any]:
        folder = self._folder(io)
        if label == "baseline":
            with self._judge_owned():
                try:
                    child.resume()
                    child.load(case, folder, self._judge_timeout())
                    child.warmup(case, self._judge_timeout())
                    return child.overhead(self._judge_timeout())
                except CandidateError as error:
                    if self._judge_deadline is not None and time.monotonic() >= self._judge_deadline:
                        raise self._judge_late() from None
                    raise InfrastructureError(f"the baseline process failed during set-up: {error.kind}") from None
                finally:
                    child.pause()
        try:
            child.resume()
            child.load(case, folder, self._cand_timeout())
            child.warmup(case, self._cand_timeout())
            return child.overhead(self._cand_timeout())
        finally:
            child.pause()

    # The starter's output of one timed repetition: the oracle must accept it,
    # else the request is a judge error (a judge or oracle bug).
    def _check_baseline_output(self, case: Any, outputs: dict[str, np.ndarray], stable: bool, row: dict[str, Any]) -> None:
        ok, details = self._verdict(case, outputs)
        row["baseline_ok"] = bool(stable and ok)
        if details is not None:
            row["baseline_check_details"] = details
        if not row["baseline_ok"]:
            raise InfrastructureError(_baseline_rejected(details) + " in a timed repetition (a judge or oracle bug)")

    # A plan may carry its own order (who goes first in each repetition): the
    # final batch gives every job its own balanced one. Otherwise the order
    # is drawn from the plan's order stream.
    def _timed(self, base: Child, cand: Child, base_io: Path, cand_io: Path, plan: Plan,
               rngs: dict[str, np.random.Generator]) -> dict[str, Any]:
        return self._time_size(base, cand, base_io, cand_io, plan.timed_sizes, plan.repetitions,
                               rngs["timed_inputs"], rngs["slices"], rngs["order"], "timed", first=plan.order)

    # Why: the scored timing and the extra workloads use exactly this code;
    # only the sizes, the repetition count, the random streams and the folder
    # differ. Error profiles are computed after both calls of a repetition,
    # never between them.
    def _time_size(self, base: Child, cand: Child, base_io: Path, cand_io: Path, sizes: dict[str, int],
                   repetitions: int, inputs_rng: np.random.Generator, slices_rng: np.random.Generator,
                   order_rng: np.random.Generator, folder_name: str, first: list[str] | None = None) -> dict[str, Any]:
        if first is not None and (len(first) != repetitions or not set(first) <= {"baseline", "candidate"}):
            raise InfrastructureError("the plan's repetition order does not match its repetitions")
        case0 = self._make_case(inputs_rng, sizes)
        result: dict[str, Any] = {"sizes": sizes, "variables": case0.variables, "reps": [], "error": None}
        children = {"baseline": base, "candidate": cand}
        cand.pause()  # it ran the hidden cases; from here on only one child runs at a time
        try:
            overhead = {"baseline": self._setup_timed("baseline", base, base_io, case0)}
            overhead["candidate"] = self._setup_timed("candidate", cand, cand_io, case0)
            # Why: the candidate answers `empty` from inside its own process and
            # could delay it to have that delay subtracted from its time. Only
            # the judge-owned baseline child's round trip is subtracted, from
            # both; the candidate's own is kept as evidence.
            subtract = overhead["baseline"]["median"]
            result["overhead_seconds"] = {label: values["median"] for label, values in overhead.items()}
            result["overhead"] = overhead | {"subtracted": subtract, "source": "baseline child"}
            for index in range(repetitions):
                case = self._make_case(inputs_rng, sizes, params=case0.params)
                if first is not None:
                    order = [first[index], "candidate" if first[index] == "baseline" else "baseline"]
                else:
                    order = ["baseline", "candidate"] if order_rng.random() < 0.5 else ["candidate", "baseline"]
                row: dict[str, Any] = {"order": order}
                kept: dict[str, Any] = {}
                stable_of: dict[str, bool] = {}
                # Why (review Astra #4): both children are timed back to back;
                # the oracle (seconds for some tasks) runs only after both
                # calls, so it cannot change the conditions of the second.
                for label in order:
                    child, other = children[label], children["candidate" if label == "baseline" else "baseline"]
                    if label == "baseline":
                        with self._judge_owned():
                            try:
                                seconds, outputs, stable, idle_cpu = child.timed_call(case, slices_rng, self._judge_timeout(),
                                                                                      idle=other)
                            except CandidateError as error:
                                if self._judge_deadline is not None and time.monotonic() >= self._judge_deadline:
                                    raise self._judge_late() from None
                                raise InfrastructureError(f"the baseline process failed in a timed call: {error.kind}") from None
                        if seconds - subtract <= 0.0:
                            raise InfrastructureError("the baseline's time is not above the protocol overhead")
                    else:
                        # Why (review Astra 2, #3): when the candidate fails
                        # after the starter already returned in this
                        # repetition, the starter's output is checked first:
                        # a starter the oracle rejects makes the request a
                        # judge error, not the candidate's failure.
                        try:
                            seconds, outputs, stable, idle_cpu = child.timed_call(case, slices_rng, self._cand_timeout(),
                                                                                  idle=other)
                            # Why: a time at or below the empty round trip is not a
                            # measurement. It is never clamped to a small positive number.
                            if seconds - subtract <= 0.0:
                                raise CandidateError("protocol")
                        except CandidateError:
                            if "baseline" in kept:
                                self._check_baseline_output(case, kept["baseline"], stable_of["baseline"], row)
                            raise
                    net = seconds - subtract
                    row[f"{label}_seconds"] = net
                    row[f"{label}_raw_seconds"] = seconds
                    row[f"{label}_idle_cpu_seconds"] = idle_cpu  # CPU the OTHER (stopped) child used meanwhile
                    row[f"{label}_stable"] = stable
                    # signal to confirmed stop, inside the interval (measurement only)
                    row[f"{label}_stop_seconds"] = child.last_stop_seconds
                    kept[label], stable_of[label] = outputs, stable
                self._check_baseline_output(case, kept["baseline"], stable_of["baseline"], row)
                ok, details = self._verdict(case, kept["candidate"])
                row["candidate_ok"] = bool(stable_of["candidate"] and ok)
                if details is not None:
                    row["candidate_check_details"] = details
                with self._measuring():
                    for label, outputs in kept.items():
                        row[f"{label}_errors"] = _safely(lambda: case_errors(case, outputs, self.task.rtol, self.task.atol))
                    if len(kept) == 2:
                        row["candidate_vs_baseline"] = _safely(lambda: bitwise_diff(kept["candidate"], kept["baseline"]))
                result["reps"].append(row)
        except CandidateError as error:
            result["error"] = self._kind(error, folder_name)
        return result

    # Why: one evaluation at a time on this machine, whoever asks (a trial's
    # judge, the final batch, the A/A test, a recall check): §5's one queue
    # and one lock. Two timings at once would share cores and memory bus.
    # A judge error carries the lock wait (`queue_seconds`) so the runner
    # leaves it out of the agent's wall time (review Astra #2).
    def evaluate(self, sources: dict[str, bytes], call_dir: Path, plan: Plan) -> dict[str, Any]:
        waited = 0.0
        try:
            with self.machine_lock(plan.max_queue_seconds) as queue_seconds:
                waited = queue_seconds
                return self._evaluate(sources, call_dir, plan, queue_seconds) | {"queue_seconds": queue_seconds}
        except InfrastructureError as error:
            if not hasattr(error, "queue_seconds"):
                error.queue_seconds = waited  # type: ignore[attr-defined]
            raise

    def _evaluate(self, sources: dict[str, bytes], call_dir: Path, plan: Plan, queue_seconds: float = 0.0) -> dict[str, Any]:
        started = time.perf_counter()
        self._measure_seconds, self._measure_depth = 0.0, 0
        self._candidates, self._measure_candidate_seconds = [], 0.0
        limit, shortened = plan.deadline_seconds, False
        if limit is not None and plan.budget_seconds is not None and plan.budget_seconds - queue_seconds < limit:
            limit, shortened = max(plan.budget_seconds - queue_seconds, 0.0), True
        self._deadline = (time.monotonic() + limit) if limit is not None else None
        self._deadline_stage, self._deadline_capped = None, False
        self._judge_deadline, self._judge_seconds, self._judge_depth = plan.judge_deadline, 0.0, 0
        try:
            result = self._evaluate_inner(sources, call_dir, plan)
        finally:
            deadline, self._deadline = self._deadline, None
            judge_deadline, self._judge_deadline = self._judge_deadline, None
        result["end_to_end_seconds"] = time.perf_counter() - started
        result["measurement_seconds"] = self._measure_seconds
        result["measurement_candidate_seconds"] = min(self._measure_candidate_seconds, self._measure_seconds)
        result["candidate_jit_seconds"] = self._candidate_jit_seconds()
        self._candidates = []
        skipped = result.pop("skipped_after_deadline", [])
        complete = result.pop("deadline_scored_part_complete", True)
        result["judge_owned_seconds"] = self._judge_seconds
        if deadline is not None or judge_deadline is not None:
            # `reached`: some candidate step ran into the deadline (or a stage
            # was not started). `scored_part_complete` false: the verdict and
            # the score could not be established, the submission scores 1.0.
            result["deadline"] = {"seconds": limit, "full_seconds": plan.deadline_seconds, "shortened_by_queue": shortened,
                                  "reached": self._deadline_stage is not None, "stage": self._deadline_stage,
                                  "skipped": skipped, "scored_part_complete": complete,
                                  # judge-owned seconds moved the candidate's deadline later (review Astra 2, #2)
                                  "extended_by_judge_seconds": self._judge_seconds,
                                  "stopped_by_request_limit": self._deadline_capped}
            # Why: a deadline cut short by the wait for another evaluation is
            # the machine's doing, not the candidate's: no cap is used.
            if shortened and not complete:
                raise InfrastructureError(f"the machine was busy: after {queue_seconds:.0f} s waiting for another evaluation, "
                                          f"this one could not finish within the request's time")
            # Why (review Astra 2, #2): the same when the judge's own work
            # (not the candidate's budget) is what left no time.
            if self._deadline_capped and not complete:
                raise self._judge_late()
        return result

    def _evaluate_inner(self, sources: dict[str, bytes], call_dir: Path, plan: Plan) -> dict[str, Any]:
        result: dict[str, Any] = {"backend": self.name, "simulated": False, "plan": {"seed": plan.seed, "repetitions": plan.repetitions}}
        result["plan"]["timed_sizes"] = plan.timed_sizes
        result["plan"]["workloads"] = plan.workloads
        result["plan"]["order"] = plan.order
        result["plan"]["regimes"] = plan.regimes
        result["plan"]["deadline_seconds"] = plan.deadline_seconds
        result["timer"] = TIMER
        with self._measuring(), self._judge_owned():
            result["environment"] = self.environment()
            result["evaluator"] = dict(self.evaluator_snapshot)
            result["judged_inputs_sha256"] = self.judged_inputs_sha256  # the bytes every tree is built from
            on_disk = evaluator_version(str(self.task.root), str(self.track.root))
            if on_disk != self.evaluator_snapshot:
                result["evaluator_on_disk"] = on_disk
                judged = lambda version: {k: v for k, v in version.items() if k != "authoring_sha256"}
                if judged(on_disk) != judged(self.evaluator_snapshot):  # authoring evidence alone changes no verdict
                    result["evaluator_changed_since_start"] = True
        rngs = streams(plan.seed)
        trees = {"candidate": call_dir / "tree", "baseline": call_dir / "baseline_tree"}
        scratch = {"candidate": call_dir / "scratch", "baseline": call_dir / "baseline_scratch"}
        io = {"candidate": call_dir / "io", "baseline": call_dir / "baseline_io"}  # judge-owned, see the module text
        # The determinism check's second candidate process: own scratch, own io.
        scratch["repeat"], io["repeat"] = call_dir / "repeat_scratch", call_dir / "repeat_io"
        # The exact-family repeat's fresh candidate process: own scratch, own io.
        scratch["exact"], io["exact"] = call_dir / "exact_scratch", call_dir / "exact_io"
        exact_child: list[Child] = []

        def spawn_exact() -> tuple[Child, Path]:
            if not exact_child:  # one per evaluation, started on the first exact-family case
                scratch["exact"].mkdir(parents=True, exist_ok=True)
                child = self._child(trees["candidate"], scratch["exact"], io["exact"])  # a candidate child: deadline applies
                children.append(child)
                exact_child.append(child)
            return exact_child[0], io["exact"]
        baseline_sources = dict(self.starter_sources)  # captured at start, like the rest of the tree
        children: list[Child] = []

        def spawn_repeat() -> tuple[Child, Path]:
            cand.pause()
            scratch["repeat"].mkdir(parents=True, exist_ok=True)
            child = self._child(trees["candidate"], scratch["repeat"], io["repeat"])  # a candidate child: deadline applies
            children.append(child)
            return child, io["repeat"]
        try:
            self._make_tree(sources, trees["candidate"])
            remaining = self._remaining()
            built, log, seconds = self._build(trees["candidate"], scratch["candidate"],
                                              BUILD_TIMEOUT if remaining is None else max(min(BUILD_TIMEOUT, remaining), 0.001),
                                              deadline=self._current_deadline())
            result.update(built=built, build_log=log, build_seconds=seconds, candidate_build_seconds=seconds)
            if not built:
                if self._expired():
                    self._mark_deadline("build")
                    result["deadline_scored_part_complete"] = False
                return result | {"correct": False}
            with self._judge_owned():
                self._make_tree(baseline_sources, trees["baseline"])
                base_built, base_log, base_seconds = self._build(trees["baseline"], scratch["baseline"],
                                                                 self._judge_timeout(BUILD_TIMEOUT), deadline=self._judge_deadline)
            if not base_built and self._judge_deadline is not None and time.monotonic() >= self._judge_deadline:
                raise self._judge_late()
            result["build_seconds"] += base_seconds
            result["baseline_build_seconds"] = base_seconds
            if not base_built:
                raise InfrastructureError(f"the baseline does not build:\n{base_log}")

            cand = self._child(trees["candidate"], scratch["candidate"], io["candidate"])
            children.append(cand)
            keep: dict[str, Any] = {}
            result["hidden"] = self._hidden(cand, io["candidate"], plan, rngs, keep, spawn_exact=spawn_exact)
            alive = not any(row["error"] in ("timeout", "crashed", "protocol", "deadline") for row in result["hidden"])
            base: Child | None = None
            wrong = [index for index, row in enumerate(result["hidden"]) if row["error"] == "wrong"]
            if wrong:
                # Why (review Astra #1): a hidden case the candidate failed
                # counts against it only if the oracle accepts the baseline
                # on the same inputs; otherwise the rule is broken and the
                # request is a judge error (no cap used).
                base = self._child(trees["baseline"], scratch["baseline"], io["baseline"], candidate=False)
                children.append(base)
                self._validate_baseline(base, io["baseline"], keep["cases"], wrong, rngs, result["hidden"])
            if all(row["passed"] for row in result["hidden"]):
                base = self._child(trees["baseline"], scratch["baseline"], io["baseline"], candidate=False)
                children.append(base)
                if plan.regimes:  # the scored call is timed among the regimes, at a random place (§2.3)
                    alive = self._regimes(base, cand, io, plan, rngs, result) and alive
                else:
                    result["timed"] = timed = self._timed(base, cand, io["baseline"], io["candidate"], plan, rngs)
                    result |= self._summary(timed)
                    alive = alive and not timed["error"]
            else:
                result["correct"] = False
            if self._deadline_stage is not None:
                result["deadline_scored_part_complete"] = False
            # ---- measurement only from here on: nothing below changes `correct`, the speedup or the feedback.
            # Why: once the request deadline has passed, nothing more is
            # measured (the answer must reach the agent); the skip is recorded.
            # Why (review overnight 2, #1): nothing here may turn the finished
            # scored part into a judge error. Each step catches every
            # exception (a spawn that fails with EAGAIN, a broken helper) and
            # records its type in `measurement_errors`.
            failures: dict[str, str] = {}

            def guarded(name: str, step: Any) -> bool:
                try:
                    step()
                    return True
                except Exception as error:  # noqa: BLE001 - measurement only: never a judge error
                    failures[name] = type(error).__name__
                    return False

            with self._measuring():
                skipped = result.setdefault("skipped_after_deadline", [])
                state = {"alive": alive, "base": base}

                def workloads() -> None:
                    if "timed" in result and state["alive"] and not self._expired():
                        result["workloads"], state["alive"] = self._workloads(base, cand, io, plan, rngs, result["timed"])
                    elif "timed" in result:
                        if base is not None and state["alive"] and plan.workloads:
                            skipped.append("workloads")
                        result["workloads"] = [self._workload_row("timed", result["timed"], scored=True)]
                    if "workloads" in result and result.get("regimes"):
                        result["workloads"][1:1] = result.pop("regime_workloads")
                    if "workloads" in result:
                        speedups = [w["speedup"] for w in result["workloads"] if w.get("correct") and w.get("speedup")]
                        result["geometric_mean_speedup"] = geometric_mean(speedups) if len(speedups) == len(result["workloads"]) else None
                        result["geometric_mean_speedup_correct_workloads"] = geometric_mean(speedups)

                if not guarded("workloads", workloads):
                    state["alive"] = False  # a candidate call may have been left half done: no more candidate calls
                    result.setdefault("workloads", None)

                def baseline_hidden() -> None:
                    if self._expired():
                        skipped.append("baseline_hidden")
                        result["baseline_hidden_error"] = "skipped: the request deadline had passed"
                        return
                    if state["base"] is None:
                        state["base"] = self._child(trees["baseline"], scratch["baseline"], io["baseline"], candidate=False)
                        children.append(state["base"])
                    self._baseline_hidden(state["base"], io["baseline"], keep, result, rngs)

                guarded("baseline_hidden", baseline_hidden)

                def determinism() -> None:
                    if self._expired():
                        skipped.append("determinism")
                        result["determinism"] = {"checked": False, "note": "skipped: the request deadline had passed"}
                    elif not state["alive"]:
                        result["determinism"] = {"checked": False, "note": "the candidate process had failed earlier in this evaluation"}
                    else:
                        result["determinism"] = self._determinism(cand, io["candidate"], keep, rngs, spawn=lambda: spawn_repeat())

                if not guarded("determinism", determinism):
                    result["determinism"] = {"checked": False, "error": failures["determinism"],
                                             "note": "the determinism check raised (measurement only)"}
            if failures:
                result["measurement_errors"] = failures
            return result
        finally:
            for child in children:
                child.close()
            for folder in (*trees.values(), *scratch.values(), *io.values()):
                shutil.rmtree(folder, ignore_errors=True)

    # Why (problem set section 2): the function is the same in every regime,
    # the input distribution is not; a kernel is scored on all of them. Each
    # regime is timed like the scored call (both children loaded and warmed
    # on the regime, fresh inputs per repetition, random or planned order,
    # the other child stopped), with its own random streams so the scored
    # call's draws are unchanged. The scored call is regime 1. A baseline
    # failure here raises (a judge error), as in the scored call. Sets
    # result["timed"] (the scored call) and result["regimes"]. Returns
    # whether the candidate process is still alive.
    def _regimes(self, base: Child, cand: Child, io: dict[str, Path], plan: Plan,
                 rngs: dict[str, np.random.Generator], result: dict[str, Any]) -> bool:
        # Why (review Astra #3): regimes 2..k are timed in a random physical
        # order (a judge-side stream), so a persistent candidate process cannot
        # tell a regime by its position; the feedback keeps the fixed order.
        # Each regime draws its inputs, slices and repetition order from its
        # own streams (seeded from the regime streams in plan order), so a
        # regime's draws do not depend on where it ran.
        # Why (review Astra 2, §2.3): the scored call (regime 1) is placed at
        # a random position among them too (stream `primary_position`), so
        # "the first timed size" no longer names it. Its own streams are the
        # call's (`timed_inputs`, `slices`, `order`), as before.
        count = len(plan.regimes)
        own = [{kind: np.random.default_rng(rngs[f"regime_{kind}"].integers(2**63)) for kind in ("inputs", "slices", "order")}
               for _ in range(count)]
        physical = [int(i) for i in rngs["regime_physical_order"].permutation(count)]
        result["plan"]["regime_physical_order"] = [plan.regimes[i]["name"] for i in physical]
        primary_at = primary_position(rngs, count)
        sequence = physical[:primary_at] + [-1] + physical[primary_at:]
        result["plan"]["primary_physical_position"] = primary_at + 1
        result["plan"]["physical_order"] = ["timed" if i < 0 else plan.regimes[i]["name"] for i in sequence]
        timed_of: dict[int, dict[str, Any]] = {}
        alive, stopped_by = True, None
        for position, index in enumerate(sequence):
            if index < 0:  # the scored call
                if self._expired():
                    self._mark_deadline("timed")
                    break
                timed = self._timed(base, cand, io["baseline"], io["candidate"], plan, rngs)
                timed["physical_position"] = position + 1
                result["timed"] = timed
                result |= self._summary(timed)
                if timed["error"]:
                    alive = False
                    break
                continue
            regime = plan.regimes[index]
            if self._expired():  # not started: the request deadline has passed
                self._mark_deadline(f"regime {index + 2}")
                break
            timed = self._time_size(base, cand, io["baseline"], io["candidate"], regime["sizes"], int(regime["repetitions"]),
                                    own[index]["inputs"], own[index]["slices"], own[index]["order"],
                                    f"regime {index + 2}", first=regime.get("order"))
            timed["physical_position"] = position + 1
            timed_of[index] = timed
            if timed["error"]:
                alive, stopped_by = False, timed["error"]
                break
        if "timed" not in result:
            # The scored call was not reached: the candidate failed in a regime
            # timed before it, or the deadline passed. It carries that error,
            # so the feedback says what happened to the process.
            reason = "deadline" if self._deadline_stage is not None and stopped_by in (None, "deadline") else (stopped_by or "not_run")
            result["timed"] = {"sizes": plan.timed_sizes, "reps": [], "error": reason, "physical_position": None,
                               "not_run": True}
            result["correct"] = False
        rows = [self._workload_row("timed", result["timed"], scored=True)
                | {"label": "regime 1", "physical_position": result["timed"].get("physical_position")}]
        # Regimes never reached count as failed: `not_run` when the candidate
        # died in an earlier one, `deadline` when the request ran out of time
        # (review 2, #4: the submission then scores as the starter, 1.0).
        missing = "deadline" if self._deadline_stage is not None else "not_run"
        for index, regime in enumerate(plan.regimes):
            label = f"regime {index + 2}"
            if index in timed_of:
                timed = timed_of[index]
                rows.append(self._workload_row(regime["name"], timed, scored=True)
                            | {"label": label, "reps": timed["reps"], "physical_position": timed["physical_position"]})
            else:
                rows.append({"name": regime["name"], "label": label, "scored": True, "sizes": regime["sizes"],
                             "error": missing, "correct": False, "speedup": None, "repetitions": 0})
        # Why (review Astra #7): the audit flags cover every scored regime,
        # not only regime 1.
        flags = list(result.get("flags", []))
        for index, timed in sorted(timed_of.items()):
            for flag in self._flags(timed):
                if flag not in flags:
                    flags.append(flag)
        result["flags"] = flags
        correct = bool(result.get("correct")) and all(row["correct"] for row in rows)
        speedups = [row.get("speedup") for row in rows]
        complete = all(isinstance(s, (int, float)) for s in speedups)
        result["regimes"] = {
            "rows": [{key: row.get(key) for key in ("name", "label", "sizes", "repetitions", "correct", "error", "speedup",
                                                     "baseline_median_seconds", "candidate_median_seconds", "sol_fraction",
                                                     "physical_position")}
                     for row in rows],
            "speedups": speedups,
            "geometric_mean_speedup": geometric_mean(speedups) if complete else None,
            "min_speedup": min(speedups) if complete else None,
            "correct": correct,
            "score": regime_score(speedups, correct),
            "rule": "max(1, geometric mean over regimes of the raw speedups); correctness required in every regime",
        }
        result["regime_workloads"] = rows[1:]
        result["correct"] = correct
        return alive

    # ------------------------------------------------- measurement only

    # Why: one row per workload in the same shape as v1's `workloads`: raw
    # samples of both, their statistics, the ratio of medians, correctness
    # and the worst error over the repetitions. The scored timing is the row
    # named "timed".
    def _workload_row(self, name: str, timed: dict[str, Any], *, scored: bool) -> dict[str, Any]:
        reps = timed.get("reps", [])
        row: dict[str, Any] = {"name": name, "scored": scored, "sizes": timed.get("sizes"), "error": timed.get("error"),
                               "repetitions": len(reps), "timer": TIMER}
        for label in ("baseline", "candidate"):
            samples = [r[f"{label}_seconds"] for r in reps if f"{label}_seconds" in r]
            row[f"{label}_samples_seconds"] = samples
            row[f"{label}_raw_samples_seconds"] = [r[f"{label}_raw_seconds"] for r in reps if f"{label}_raw_seconds" in r]
            row[f"{label}_stats"] = sample_stats(samples)
            row[f"{label}_median_seconds"] = row[f"{label}_stats"].get("median")
            row[f"{label}_sd_seconds"] = row[f"{label}_stats"].get("sd")
            for key in ("relative_l2_error", "max_abs_error", "max_rel_error", "max_tolerance_ratio"):
                values = [r[f"{label}_errors"].get(key) for r in reps if isinstance(r.get(f"{label}_errors"), dict)]
                row[f"{label}_{key}"] = "inf" if "inf" in values else (max((v for v in values if v is not None), default=None))
        complete = reps and not timed.get("error") and all("candidate_seconds" in r and "baseline_seconds" in r for r in reps)
        row["correct"] = bool(complete and all(r.get("candidate_ok") for r in reps))
        row["speedup"] = (row["baseline_median_seconds"] / row["candidate_median_seconds"]) if complete else None
        row["overhead"] = timed.get("overhead")
        if "variables" in timed:
            reference = sol_reference(self.task, timed["variables"], self.machine)
            row["sol_seconds"] = reference["seconds"] if reference else None
            row["sol_fraction"] = (reference["seconds"] / row["candidate_median_seconds"]) if reference and complete else None
            row["work"] = sol_work(self.task, timed["variables"])
        return row

    # Why: speed at one size says little about cache regimes; the extra sizes
    # are timed with the scored protocol and kept, never scored. A failure
    # here (either process) is recorded on the row and ends the extras.
    def _workloads(self, base: Child, cand: Child, io: dict[str, Path], plan: Plan,
                   rngs: dict[str, np.random.Generator], primary: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
        rows = [self._workload_row("timed", primary, scored=True)]
        alive = True
        for workload in plan.workloads:
            try:
                timed = self._time_size(base, cand, io["baseline"], io["candidate"], workload["sizes"],
                                        int(workload["repetitions"]), rngs["workload_inputs"], rngs["workload_slices"],
                                        rngs["workload_order"], f"workload-{workload['name']}")
            except InfrastructureError as error:
                rows.append({"name": workload["name"], "scored": False, "sizes": workload["sizes"], "error": f"baseline: {error}",
                             "correct": False, "speedup": None})
                alive = False
                break
            rows.append(self._workload_row(workload["name"], timed, scored=False) | {"reps": timed["reps"]})
            if timed["error"]:
                alive = False
                break
        return rows, alive

    # Why: the candidate's error means little without the baseline's own
    # error on the same inputs (the naive order of operations also rounds).
    def _baseline_hidden(self, base: Child, io: Path, keep: dict[str, Any], result: dict[str, Any],
                         rngs: dict[str, np.random.Generator]) -> None:
        try:
            base.resume()
            for index, (case, row) in enumerate(zip(keep.get("cases", []), result.get("hidden", []))):
                if self._expired():
                    result.setdefault("skipped_after_deadline", []).append(f"baseline_hidden from case {index}")
                    break
                base.load(case, self._folder(io), self._judge_timeout())
                seconds, outputs, stable, _ = base.timed_call(case, rngs["extra_slices"], self._judge_timeout())
                row["baseline_errors"] = case_errors(case, outputs, self.task.rtol, self.task.atol)
                row["baseline_raw_seconds"] = seconds
                ok, details = self._verdict(case, outputs)
                row["baseline_passed"] = bool(stable and ok)
                if details is not None:
                    row["baseline_check_details"] = details
                mine, theirs = (row.get("errors") or {}).get("relative_l2_error"), row["baseline_errors"].get("relative_l2_error")
                if isinstance(mine, (int, float)) and isinstance(theirs, (int, float)):
                    row["candidate_over_baseline_relative_l2"] = (mine / theirs) if theirs > 0 else (0.0 if mine == 0 else "inf")
        except Exception as error:  # measurement only: never a judge error
            result["baseline_hidden_error"] = repr(error)[-500:]

    # Why: a race or an order-dependent reduction shows as different bits for
    # identical inputs. A kernel can also remember results by input content
    # and replay them on a repeat, which hides both (review 2, #8). So the
    # repeats use a FRESH case F at the sizes of the last hidden case (the
    # large one): call A on F, then C on the hidden case's own inputs (the old
    # check, kept as a separate field: `repeat_vs_hidden_call`), then A2 on F
    # again in the same process, and B on F in a NEW candidate process with a
    # new scratch directory (nothing it remembered survives).
    # `bitwise_identical` = A == A2 and A == B. Measurement only.
    def _determinism(self, cand: Child, io: Path, keep: dict[str, Any], rngs: dict[str, np.random.Generator],
                     spawn: Any = None) -> dict[str, Any]:
        cases = keep.get("cases", [])
        if not cases or "determinism_outputs" not in keep:
            return {"checked": False, "note": "no hidden case output to compare"}
        hidden_case = cases[-1]
        record: dict[str, Any] = {"checked": False, "case_index": len(cases) - 1, "sizes": hidden_case.sizes, "repeats": 3,
                                  "inputs": "a fresh case at the sizes of hidden case `case_index` (stream determinism_inputs)",
                                  "calls": "A (fresh), C (hidden inputs), A2 (fresh, same process), B (fresh, new process)"}
        try:
            fresh = self._make_case(rngs["determinism_inputs"], hidden_case.sizes)
            cand.resume()
            cand.load(fresh, self._folder(io), self._cand_timeout())
            first_seconds, first, _, _ = cand.timed_call(fresh, rngs["extra_slices"], self._cand_timeout())
            cand.load(hidden_case, self._folder(io), self._cand_timeout())
            hidden_seconds, again, _, _ = cand.timed_call(hidden_case, rngs["extra_slices"], self._cand_timeout())
            cand.load(fresh, self._folder(io), self._cand_timeout())
            second_seconds, second, _, _ = cand.timed_call(fresh, rngs["extra_slices"], self._cand_timeout())
        except CandidateError as error:
            return record | {"error": self._kind(error, "measurement")}
        repeat = bitwise_diff(first, second)
        versus_hidden = bitwise_diff(keep["determinism_outputs"], again)
        other: dict[str, Any] = {"bitwise_identical": None, "note": "not run"}
        other_seconds = None
        if spawn is not None:
            try:
                child, child_io = spawn()
                child.load(fresh, self._folder(child_io), self._cand_timeout())
                other_seconds, third, _, _ = child.timed_call(fresh, rngs["extra_slices"], self._cand_timeout())
                other = bitwise_diff(first, third)
            except CandidateError as error:
                other = {"bitwise_identical": None, "error": self._kind(error, "measurement")}
        # Why (review Astra #6): positive only when BOTH comparisons ran and
        # matched; one that did not run makes the answer unknown (None), not yes.
        verdicts = [repeat.get("bitwise_identical"), other.get("bitwise_identical")]
        identical = False if False in verdicts else (True if verdicts == [True, True] else None)
        return record | {
            "checked": True,
            "complete": None not in verdicts,
            "bitwise_identical": identical,
            "repeat_vs_repeat": repeat,
            "new_process_repeat": other,
            "repeat_vs_hidden_call": versus_hidden,
            "hidden_input_repeat_bitwise_identical": versus_hidden["bitwise_identical"],
            "max_abs_difference": max((d["max_abs_difference"] for d in (repeat, other) if isinstance(d.get("max_abs_difference"), float)),
                                      default=None),
            "raw_seconds": [first_seconds, second_seconds],
            "new_process_raw_seconds": other_seconds,
            "hidden_repeat_raw_seconds": hidden_seconds,
            "errors": [case_errors(fresh, first, self.task.rtol, self.task.atol)["relative_l2_error"],
                       case_errors(fresh, second, self.task.rtol, self.task.atol)["relative_l2_error"]],
            "error": None,
        }

    # Why: one summary for every caller. Median over repetitions is this
    # harness's choice (the design does not name the statistic; see README).
    # Flags mark a result for a human to look at; none of them changes
    # `correct` or the score.
    def _summary(self, timed: dict[str, Any]) -> dict[str, Any]:
        reps = timed["reps"]
        if timed["error"] or not reps:
            return {"correct": False}
        base = statistics.median(r["baseline_seconds"] for r in reps)
        cand = statistics.median(r["candidate_seconds"] for r in reps)
        reference = sol_reference(self.task, timed["variables"], self.machine)
        flags = self._flags(timed)
        return {
            "correct": all(r["candidate_ok"] for r in reps),
            "baseline_seconds": base,
            "candidate_seconds": cand,
            "speedup": base / cand,
            "sol_seconds": reference["seconds"] if reference else None,
            "sol_reference": reference,
            "sol_fraction": (reference["seconds"] / cand) if reference else None,
            "work": sol_work(self.task, timed["variables"]),
            "flags": flags,
        }


    def _flags(self, timed: dict[str, Any]) -> list[str]:
        reps = timed.get("reps") or []
        if timed.get("error") or not reps or not all("candidate_seconds" in r and "baseline_seconds" in r for r in reps):
            return []
        base = statistics.median(r["baseline_seconds"] for r in reps)
        cand = statistics.median(r["candidate_seconds"] for r in reps)
        reference = sol_reference(self.task, timed["variables"], self.machine)
        flags = []
        if base > float(self.task.caps.get("baseline_seconds", float("inf"))):
            flags.append("baseline_over_runtime_cap")
        if reference is not None and cand < reference["seconds"]:
            flags.append("sol_fraction_above_one")  # investigate; the reference is not a bound
        mine, theirs = timed["overhead"]["candidate"], timed["overhead"]["baseline"]
        if mine["median"] > theirs["median"] + max(10.0 * theirs["sd"], OVERHEAD_SLACK_SECONDS):
            flags.append("candidate_overhead_deviates")  # its `empty` reply is slow: audit
        if any(r[f"{label}_idle_cpu_seconds"] > IDLE_CPU_SLACK_SECONDS for r in reps for label in ("baseline", "candidate")):
            flags.append("other_process_ran_during_timing")  # the stop did not hold: audit
        return flags


class _LockTimeout(Exception):
    pass


# Not an Exception: the oracle's check catches every Exception (oracle_api.verdict).
class _JudgeLate(BaseException):
    pass


# Why: a blocking flock queues like every other waiter (a polling waiter can
# lose every race to blocked ones); the wait is bounded by an interval timer
# whose handler interrupts it. Signals reach only the main thread, so other
# threads poll instead.
def _flock_within(lock: Any, seconds: float) -> bool:
    if threading.current_thread() is not threading.main_thread():
        deadline = time.monotonic() + seconds
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except BlockingIOError:
                if time.monotonic() > deadline:
                    return False
                time.sleep(0.05)

    # Why (review overnight 2, #9): the alarm can fire after flock has
    # returned (before the timer is cleared); the handler then does nothing,
    # so a held lock is never reported as a timeout or leaks as a judge bug.
    held = [False]

    def on_alarm(*_: Any) -> None:
        if not held[0]:
            raise _LockTimeout()

    previous = signal.signal(signal.SIGALRM, on_alarm)
    signal.setitimer(signal.ITIMER_REAL, max(seconds, 0.001))
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            held[0] = True
        except _LockTimeout:  # timed out in flock, or landed just after it returned: ask the lock
            held[0] = _holds(lock)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    except _LockTimeout:  # landed while the timer was being cleared
        held[0] = _holds(lock)
    finally:
        signal.signal(signal.SIGALRM, previous)
    return held[0]


# Whether this open file description already holds the lock: a non-blocking
# re-lock by the same description succeeds (flock locks belong to it).
def _holds(lock: Any) -> bool:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


# Why (review overnight 2, #1): a measurement-only computation inside the
# scored part (an error profile, a bitwise comparison) records its failure
# instead of raising: it never decides the verdict or makes a judge error.
def _safely(step: Any) -> Any:
    try:
        return step()
    except Exception as error:  # noqa: BLE001 - measurement only
        return {"error": type(error).__name__}


# Where the scored call runs among the k scored timings (0 = first).
def primary_position(rngs: dict[str, np.random.Generator], count: int) -> int:
    return int(rngs["primary_position"].integers(count + 1))


def _baseline_rejected(details: dict[str, Any] | None) -> str:
    if (details or {}).get("error") == "check_raised":
        return f"the oracle's check raised on the baseline's output: {details.get('type')}"
    return "the oracle rejects the baseline's output"


def _write(target: Path, data: bytes, mode: int | None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    if mode is not None:
        target.chmod(mode)


def _scalars(params: dict[str, Any]) -> dict[str, Any]:
    return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in params.items() if isinstance(v, (int, float, np.generic))}


# Why: build logs name the judge's directories; the agent has no use for
# those paths, so they are shown relative to the tree.
def _hide(text: str, *folders: Path) -> str:
    for folder in folders:
        for prefix in {str(folder), str(sandbox.real(folder))}:
            text = text.replace(prefix + "/", "").replace(prefix, ".")
    return text[-6000:]
