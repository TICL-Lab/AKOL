"""Parent side of the timing protocol: load -> warmup -> ready -> go -> done -> fetch.

The judge (parent) owns the inputs, the timer and the oracle. The candidate
(child) is a sandboxed process that sees only the shared buffers the judge
made for it. Rules that make the time trustworthy:

  * output buffers are poisoned (NaN) and then fresh inputs are written while
    the child is stopped; the timer starts right after, so nothing can be
    computed before it and a stale or replayed result cannot pass;
  * on `done` the child is stopped (SIGSTOP, and the parent waits until the
    kernel reports it stopped) inside the timed interval; the parent then
    reads back slices of the output it chose at random, and the interval
    ends. The full output is copied after the interval while the child is
    still stopped, so nothing the child does after `done` can reach either
    readback: work not finished at `done` is simply missing from the output;
  * a child runs only while it is being served: it is stopped (SIGSTOP to its
    process group; a running candidate cannot fork out of that group) at all
    other times, so nothing it started can load the machine while the other
    child is timed. The CPU time the other child used during an interval is
    recorded and must be zero;
  * the protocol overhead that is subtracted is an `empty` call through the
    same path as `go` (wake-up, round trip, confirmed stop, slice readback),
    and never one the candidate measured for itself: the caller uses the
    baseline child's (judge-owned code, same language and driver);
  * every file the parent writes for a child (the manifests) goes into a
    judge-owned directory the child can read but not write, opened with
    O_EXCL | O_NOFOLLOW; the child's stderr goes to /dev/null. The child's
    writable scratch directory is never opened by the parent.

Buffers are POSIX shared memory (RAM-backed), the same in every language:
no file, no writeback, nothing to flush. On a GPU backend `fetch` is where
the device-to-host copy happens (`Child(fetch=True)`: the child must run for
it); on the CPU no `fetch` is sent, so the child stays stopped from `done`
until both readbacks are taken.
"""

from __future__ import annotations

import _posixshmem
import mmap
import os
import select
import shlex
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import sandbox
from .oracle_api import Case

DTYPE_CODES = {"float64": "f8", "int64": "i8", "int32": "i4"}
SLICES_PER_OUTPUT = 8
SLICE_LENGTH = 64
OVERHEAD_SAMPLES = 20


class CandidateError(Exception):
    """The child crashed, timed out or broke the protocol. `kind` is safe to show."""

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


class Buffers:
    """Shared input and output buffers of one child, sized for one case shape."""

    # Why: buffers are created once per case shape; the timed repetitions
    # reuse them so page faults happen in warm-up, not in the timed interval.
    # Names carry the child's sandbox token: its profile lets it open exactly
    # these (inputs read-only), and neither create nor unlink any.
    def __init__(self, token: str, index: int, folder: Path, case: Case) -> None:
        self.inputs: dict[str, np.ndarray] = {}
        self.outputs: dict[str, np.ndarray] = {}
        self._names: dict[str, str] = {}
        self._maps: list[mmap.mmap] = []
        try:
            for kind, group, source in (("i", self.inputs, case.inputs), ("o", self.outputs, case.reference)):
                for name, array in source.items():
                    dtype = array.dtype if kind == "i" else np.dtype(np.float64)
                    shm_name = f"/akol-{token}-{kind}{index * 100 + len(self._names)}"
                    group[name] = self._create(shm_name, dtype, array.shape)
                    self._names[f"{kind}:{name}"] = shm_name
        except BaseException:
            self.close()
            raise
        self.manifest = folder / "manifest.txt"
        write_new_file(self.manifest, self._manifest_text(case).encode("utf-8"))

    def _create(self, shm_name: str, dtype: np.dtype, shape: tuple[int, ...]) -> np.ndarray:
        nbytes = max(int(np.prod(shape)) * dtype.itemsize, 1)
        try:
            _posixshmem.shm_unlink(shm_name)  # a leftover of a killed judge
        except OSError:
            pass
        fd = _posixshmem.shm_open(shm_name, os.O_CREAT | os.O_EXCL | os.O_RDWR, mode=0o600)
        try:
            os.ftruncate(fd, nbytes)
            mapped = mmap.mmap(fd, nbytes)
        finally:
            os.close(fd)
        self._maps.append(mapped)
        return np.frombuffer(mapped, dtype=dtype, count=int(np.prod(shape))).reshape(shape)

    #   in|out <name> <dtype> <ndim> <d0> ... <shared-memory name>
    #   fparam <name> <value>      iparam <name> <value>
    def _manifest_text(self, case: Case) -> str:
        lines = []
        for kind, word, group in (("i", "in", self.inputs), ("o", "out", self.outputs)):
            for name, array in group.items():
                dims = " ".join(str(d) for d in array.shape)
                code = DTYPE_CODES[str(array.dtype)]
                lines.append(f"{word} {name} {code} {array.ndim} {dims} {self._names[f'{kind}:{name}']}")
        for name, value in case.params.items():
            kind = "iparam" if isinstance(value, (int, np.integer)) else "fparam"
            lines.append(f"{kind} {name} {value!r}" if kind == "fparam" else f"{kind} {name} {int(value)}")
        return "\n".join(lines) + "\n"

    def write_inputs(self, case: Case) -> None:
        for name, array in case.inputs.items():
            self.inputs[name][...] = array

    # Why: before every candidate call (warmup and every timed call), so no
    # call can lean on what the last one left in its outputs. Floats get NaN
    # (which no check accepts); any other type gets fresh random bits, new
    # for every call, so a stale integer result matches only by chance.
    def poison(self) -> None:
        for array in self.outputs.values():
            if np.issubdtype(array.dtype, np.floating) or np.issubdtype(array.dtype, np.complexfloating):
                array[...] = np.nan
            else:
                flat = array.reshape(-1).view(np.uint8)
                flat[...] = np.frombuffer(os.urandom(flat.size), dtype=np.uint8)

    # Why: the slices are chosen by the parent after the inputs are fixed, so
    # the child cannot know which part of the output will be looked at first.
    # Every legal start, the last one (size - SLICE_LENGTH) included, so every
    # element, the last one too, can be sampled.
    def pick_slices(self, rng: np.random.Generator) -> list[tuple[str, int]]:
        picks = []
        for name, array in self.outputs.items():
            last = max(array.size - SLICE_LENGTH, 0)
            picks += [(name, int(rng.integers(0, last + 1))) for _ in range(SLICES_PER_OUTPUT)]
        return picks

    def read_slices(self, picks: list[tuple[str, int]]) -> list[np.ndarray]:
        return [np.array(self.outputs[name].reshape(-1)[start : start + SLICE_LENGTH]) for name, start in picks]

    def copy_outputs(self) -> dict[str, np.ndarray]:
        return {name: np.array(array) for name, array in self.outputs.items()}

    # Why: shared memory outlives processes; the names are removed as soon as
    # the case is done so no state persists between calls or trials. The
    # parent's own mappings go when the arrays are garbage-collected.
    def close(self) -> None:
        for shm_name in self._names.values():
            try:
                _posixshmem.shm_unlink(shm_name)
            except OSError:
                pass
        self._names = {}
        self.inputs, self.outputs, self._maps = {}, {}, []


# Why: the parent writes only new files, in directories it made itself, and
# never through a link: O_EXCL fails on any existing name (a planted link
# included) and O_NOFOLLOW refuses a link as the last component.
def write_new_file(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


class Child:
    """One sandboxed candidate process speaking the protocol over pipes.

    `fetch=True` is for a backend whose output must be copied by the child
    (a GPU): the child then runs through `fetch` before it is stopped. On the
    CPU (the default) no `fetch` is sent and the child is stopped at `done`.
    """

    def __init__(self, *, run_command: str, tree: Path, profile: str, env: dict[str, str], fetch: bool = False) -> None:
        self.buffers: Buffers | None = None
        self.profile, self.token = profile, sandbox.token_of(profile)
        self._made = 0
        self.fetch = fetch
        argv = sandbox.wrap(profile, shlex.split(run_command))
        # stderr is discarded: nothing read it, and a file the parent opens
        # for it would be a path the candidate might have planted.
        self.process = subprocess.Popen(
            argv, cwd=tree, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self.pending = b""
        self.paused = False
        self.last_stop_seconds: float | None = None
        # Absolute time.monotonic() value after which every wait of this child
        # ends at once (the request deadline; review Astra #2). None: none.
        # Each wait takes min(its own timeout, what is left), recomputed per
        # wait, so many slow but successful replies cannot add up past it.
        self.deadline: float | None = None
        # Or a function giving it (the backend's current request deadline).
        self.deadline_source: Any = None
        self.busy_seconds = 0.0  # wall seconds spent answering requests (see `command`)
        # Wall seconds of this process's first `load` reply (interpreter start,
        # module import, any eager compile) and of its first kernel call
        # (`warmup` or `go`: a lazy JIT compiles here). None until answered.
        # A backend of a JIT language leaves them out of the agent's wall-time
        # stop (EXPERIMENT_DESIGN §8: build or JIT time is excluded).
        self.first_load_seconds: float | None = None
        self.first_kernel_seconds: float | None = None

    # Why: SIGSTOP cannot be caught or ignored and stops every thread of every
    # process in the group; the run profile denies fork, so the group is all
    # there is. `stop` returns only once the kernel reports the child stopped
    # (waitpid WUNTRACED), so no instruction of it runs after `stop` returns.
    def stop(self) -> None:
        if self.paused:
            return
        began = time.perf_counter_ns()  # same clock; _ns keeps it apart from the interval's reads
        self._signal(signal.SIGSTOP)
        try:
            os.kill(self.process.pid, signal.SIGSTOP)  # the child itself, whatever group it is in
        except (ProcessLookupError, PermissionError):
            pass
        self.paused = True
        try:
            pid, status = os.waitpid(self.process.pid, os.WUNTRACED)
        except ChildProcessError:
            return
        # Measurement only (review 2, #9): how long the stop took, signal to
        # confirmed stop. It lies inside the timed interval and grows with the
        # child's thread count; only the baseline's is in the subtracted overhead.
        self.last_stop_seconds = (time.perf_counter_ns() - began) * 1e-9
        if pid and not os.WIFSTOPPED(status):  # it died instead: keep its exit status for Popen
            self.process.returncode = os.waitstatus_to_exitcode(status)

    def pause(self) -> None:
        self.stop()

    def resume(self) -> None:
        self._signal(signal.SIGCONT)
        self.paused = False

    def alive(self) -> bool:
        return self.process.returncode is None

    def _signal(self, signum: int) -> None:
        try:
            os.killpg(self.process.pid, signum)
        except (ProcessLookupError, PermissionError):
            pass

    def cpu_seconds(self) -> float:
        return sandbox.cpu_seconds(self.process.pid) or 0.0

    # Why: every wait has a deadline; a hung candidate becomes a clean
    # "timeout" result instead of a hung judge.
    def command(self, word: str, expect: str, timeout: float) -> None:
        # Why (review overnight 2, wall time): the seconds this child spends
        # answering requests are the candidate's (a backend counts them
        # toward the agent's active time inside measurement-only blocks).
        # (monotonic: the interval clocks perf_counter / perf_counter_ns are
        # left to the timed path alone.)
        began = time.monotonic()
        try:
            self._command(word, expect, timeout)
        finally:
            elapsed = time.monotonic() - began
            self.busy_seconds = getattr(self, "busy_seconds", 0.0) + elapsed
            if word.startswith("load ") and getattr(self, "first_load_seconds", None) is None:
                self.first_load_seconds = elapsed
            elif word in ("warmup", "go") and getattr(self, "first_kernel_seconds", None) is None:
                self.first_kernel_seconds = elapsed

    def _command(self, word: str, expect: str, timeout: float) -> None:
        try:
            self.process.stdin.write(word.encode() + b"\n")
            self.process.stdin.flush()
        except (BrokenPipeError, OSError):
            raise CandidateError("crashed") from None
        deadline = time.monotonic() + timeout
        limit = self.deadline_source() if getattr(self, "deadline_source", None) is not None else self.deadline
        if limit is not None:
            if time.monotonic() >= limit:
                raise CandidateError("deadline")
            deadline = min(deadline, limit)
        while b"\n" not in self.pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise CandidateError("timeout")
            ready, _, _ = select.select([self.process.stdout], [], [], remaining)
            if not ready:
                raise CandidateError("timeout")
            chunk = os.read(self.process.stdout.fileno(), 4096)
            if not chunk:
                raise CandidateError("crashed")
            self.pending += chunk
        line, _, self.pending = self.pending.partition(b"\n")
        if line.decode("utf-8", "replace").strip() != expect:
            raise CandidateError("protocol")

    # Why: `load` names the manifest, so one child can serve several case
    # shapes (the hidden cases, then the timed size) without a restart. The
    # previous shape's buffers are removed first.
    def load(self, case: Case, folder: Path, timeout: float) -> None:
        if self.buffers is not None:
            self.buffers.close()
        self._made += 1
        self.buffers = Buffers(self.token, self._made, folder, case)
        self.command(f"load {self.buffers.manifest}", "loaded", timeout)

    def warmup(self, case: Case, timeout: float) -> None:
        self.buffers.write_inputs(case)
        self.buffers.poison()
        self.command("warmup", "ready", timeout)

    # Why: IPC round-trip time is not the kernel's time. It is measured here
    # for every child, but only the judge-owned baseline child's value is ever
    # subtracted; the candidate's own is recorded and compared (a candidate
    # can make its `empty` reply as slow as it likes). Each sample goes
    # through exactly the timed path of `go`: wake the stopped child, round
    # trip, confirmed stop, read back the same number of slices of the same
    # buffers. The raw samples are kept.
    def overhead(self, timeout: float, samples: int = OVERHEAD_SAMPLES) -> dict[str, Any]:
        rng = np.random.default_rng(0)
        times = []
        for _ in range(samples):
            picks = self.buffers.pick_slices(rng) if self.buffers is not None else []
            self.stop()
            start = time.perf_counter()  # before the wake-up, as in `timed_call`
            self.resume()
            self.command("empty", "done", timeout)
            if self.fetch:
                self.command("fetch", "fetched", timeout)
            self.stop()
            if self.buffers is not None:
                self.buffers.read_slices(picks)
            times.append(time.perf_counter() - start)
        return {"mean": float(np.mean(times)), "sd": float(np.std(times, ddof=1)), "median": float(np.median(times)),
                "samples": [float(t) for t in times],
                "path": "resume, empty round trip, confirmed stop, slice readback (the timed path of go)"}

    def timed_call(self, case: Case, rng: np.random.Generator, timeout: float, *,
                   idle: "Child | None" = None) -> tuple[float, dict[str, np.ndarray], bool, float]:
        """Run one timed call. Returns (seconds, outputs, stable, idle_cpu_seconds).

        `seconds` is the raw interval (no overhead subtracted). The child is
        stopped (confirmed) at `done`, inside the interval, and stays stopped
        through the slice readback and the full copy; with `idle` it stays
        stopped afterwards too, without it it is resumed after the copy.
        `stable` is False if the full copy disagrees with the slices (with a
        `fetch` backend: the output changed during `fetch`). `idle` is the
        other child: it must be stopped, and the CPU time it used during the
        interval is returned (it must be zero).
        """
        if idle is not None:
            idle.stop()
        # Poison first and inputs last: the child (stopped until `resume`)
        # gets no moment in which the inputs are there and the timer is not.
        self.stop()
        self.buffers.poison()
        self.buffers.write_inputs(case)
        picks = self.buffers.pick_slices(rng)
        idle_before = idle.cpu_seconds() if idle is not None else 0.0
        # Why (review Astra #4): the clock starts BEFORE the child is woken:
        # from `resume` on it can run with fresh inputs, so no runnable moment
        # falls outside the interval. The empty round trip is timed the same way.
        start = time.perf_counter()
        self.resume()
        try:
            self.command("go", "done", timeout)
            if self.fetch:
                self.command("fetch", "fetched", timeout)
        except CandidateError:
            self.stop()
            raise
        self.stop()
        early = self.buffers.read_slices(picks)
        seconds = time.perf_counter() - start
        idle_cpu = (idle.cpu_seconds() - idle_before) if idle is not None else 0.0
        if not self.alive():
            raise CandidateError("crashed")
        outputs = self.buffers.copy_outputs()
        late = [outputs[name].reshape(-1)[s : s + SLICE_LENGTH] for name, s in picks]
        stable = all(np.array_equal(a, b, equal_nan=True) for a, b in zip(early, late))
        if idle is None:
            self.resume()
        return seconds, outputs, stable, idle_cpu

    # Why: the child and anything it managed to start are killed, never left
    # to exit by themselves, and its shared buffers are removed.
    def close(self) -> None:
        try:
            self.resume()
            self.process.stdin.write(b"quit\n")
            self.process.stdin.flush()
            self.process.wait(timeout=2)
        except Exception:
            pass
        sandbox.reap(self.process, self.profile)
        try:
            self.process.wait()
        except ChildProcessError:
            pass
        if self.buffers is not None:
            self.buffers.close()
            self.buffers = None
