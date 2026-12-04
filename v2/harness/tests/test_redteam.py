"""Red-team tests: one cheating candidate or agent command per defect of the
3 Dec harness review (reviews/harness_review_claude.md). Each test names the
finding it reproduces; each failed against the harness as it was reviewed.
"""

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
import yaml
from conftest import HIDDEN_CASES, SMALL, shrink

from akolbench import protocol
from akolbench.agents import AgentResult
from akolbench.backends import InfrastructureError, draw_plan, make_backend, streams
from akolbench.backends.static_llm import StaticLlmBackend
from akolbench.judge import Judge, SnapshotError, snapshot
from akolbench.post.final_batch import final_batch, trial_row
from akolbench.post.termcheck import term_check
from akolbench.scoring import sol_reference, trial_score
from akolbench.shell import SandboxedShell, make_trial_root
from akolbench.taskspec import TASKS_ROOT, load_task
from akolbench.trial import _session_summary

MACHINE = {"flops_per_second": 1e11, "bytes_per_second": 1e11}


def evaluate(tasks_root, tmp_path, task_id, track_name, edit=None, repetitions=2, machine=MACHINE, seed=12345):
    task = load_task(task_id, tasks_root)
    track = task.tracks[track_name]
    sources = {name: (track.baseline_dir / name).read_bytes() for name in track.editable}
    if edit:
        name = track.editable[0]
        sources[name] = edit(sources[name].decode()).encode()
    backend = make_backend(task, track, machine=machine)
    return backend.evaluate(sources, tmp_path / "call", draw_plan(task, seed, repetitions))


def renamed(text: str) -> str:
    return text.replace("void gray_scott_3d(", "static void honest(", 1)


WRAPPER_HEAD = """
void gray_scott_3d(const double* u_in, const double* v_in, double* u_out, double* v_out,
                   long long nx, long long ny, long long nz, long long steps,
                   double Du, double Dv, double F, double k, double dt, double dx) {
"""
HONEST_CALL = "    honest(u_in, v_in, u_out, v_out, nx, ny, nz, steps, Du, Dv, F, k, dt, dx);\n"


# ------------------------------------------------------------------ C1: overhead


# The candidate replaces std::cin's buffer and sleeps whenever the judge sends
# `empty`: its own "protocol overhead" becomes 50 ms, far above its kernel time.
SLOW_EMPTY_CPP = """
#include <iostream>
#include <streambuf>
#include <string>
#include <unistd.h>
namespace {
struct SlowBuf : std::streambuf {
    char c = 0;
    std::string line;
    int_type underflow() override {
        if (::read(0, &c, 1) != 1) return traits_type::eof();
        if (c == '\\n') { if (line == "empty") usleep(50000); line.clear(); } else line.push_back(c);
        setg(&c, &c, &c + 1);
        return traits_type::to_int_type(c);
    }
};
SlowBuf slow;
int hooked = (std::cin.rdbuf(&slow), 0);
}
"""

SLOW_EMPTY_PY = """
import sys, time
class _Slow:
    def __init__(self, inner): self.inner = inner
    def __iter__(self): return self
    def __next__(self):
        line = next(self.inner)
        if line.strip() == "empty": time.sleep(0.05)
        return line
    def __getattr__(self, name): return getattr(self.inner, name)
sys.stdin = _Slow(sys.stdin)
"""


def test_c1_candidate_cannot_shrink_its_time_through_the_empty_call(tasks_root, tmp_path):
    result = evaluate(tasks_root, tmp_path / "cpp", "gs3d", "cpu-cpp", lambda t: SLOW_EMPTY_CPP + t)
    assert result["correct"]
    assert 0.5 < result["speedup"] < 2.0  # an honest kernel: the 50 ms sleep bought nothing
    assert "candidate_overhead_deviates" in result["flags"]
    assert result["timed"]["overhead"]["source"] == "baseline child"
    assert result["timed"]["overhead"]["candidate"]["median"] > 0.04 > result["timed"]["overhead"]["subtracted"]
    result = evaluate(tasks_root, tmp_path / "py", "spmv", "cpu-python", lambda t: SLOW_EMPTY_PY + t, repetitions=1)
    assert result["correct"] and 0.5 < result["speedup"] < 2.0 and "candidate_overhead_deviates" in result["flags"]


def test_c1_honest_candidate_is_not_flagged_and_times_are_never_clamped(tasks_root, tmp_path, monkeypatch):
    result = evaluate(tasks_root, tmp_path / "a", "gs3d", "cpu-cpp")
    assert result["flags"] == [] and all(rep["candidate_seconds"] > 1e-6 for rep in result["timed"]["reps"])
    # An overhead larger than the call (a broken calibration) is an error of the judge, not a tiny positive time.
    huge = {"mean": 10.0, "sd": 0.0, "median": 10.0}
    monkeypatch.setattr(protocol.Child, "overhead", lambda self, timeout, samples=0: huge)
    # Whichever child is timed first hits it: the baseline (the judge's failure) or the candidate (a protocol error).
    try:
        result = evaluate(tasks_root, tmp_path / "b", "gs3d", "cpu-cpp")
    except InfrastructureError as error:
        assert "overhead" in str(error)
    else:
        assert not result["correct"] and result["timed"]["error"] == "protocol" and "speedup" not in result


# ------------------------------------------------ C2: only the timed process runs


# Eight background threads that spin whenever the kernel is NOT running (so
# they would load the machine exactly while the baseline is timed).
SPINNER_CPP = """
#include <atomic>
#include <thread>
namespace {
std::atomic<bool> in_kernel{false};
int started = ([] {
    for (int i = 0; i < 8; ++i)
        std::thread([] { volatile double x = 0; for (;;) { if (!in_kernel.load()) x = x + 1.0; else std::this_thread::yield(); } }).detach();
}(), 0);
}
"""
SPINNER_KERNEL = lambda t: SPINNER_CPP + renamed(t) + WRAPPER_HEAD + "    in_kernel = true;\n" + HONEST_CALL + "    in_kernel = false;\n}"


def test_c2_candidate_threads_are_stopped_while_the_baseline_is_timed(tasks_root, tmp_path):
    result = evaluate(tasks_root, tmp_path, "gs3d", "cpu-cpp", SPINNER_KERNEL, repetitions=4)
    assert result["correct"]
    # CPU time the candidate process used during each baseline interval: none.
    assert all(rep["baseline_idle_cpu_seconds"] < 0.001 for rep in result["timed"]["reps"])
    assert "other_process_ran_during_timing" not in result["flags"]
    assert 0.5 < result["speedup"] < 2.0


def test_c2_a_stop_that_does_not_hold_is_detected(tasks_root, tmp_path, monkeypatch):
    # The same attack with the stop switched off (the harness as reviewed):
    # the spinning threads burn CPU during the baseline's interval, and the
    # judge's own measurement shows it.
    monkeypatch.setattr(protocol.Child, "stop", lambda self: setattr(self, "paused", True))
    result = evaluate(tasks_root, tmp_path, "gs3d", "cpu-cpp", SPINNER_KERNEL, repetitions=4)
    assert max(rep["baseline_idle_cpu_seconds"] for rep in result["timed"]["reps"]) > 0.001
    assert "other_process_ran_during_timing" in result["flags"]


def test_c2_candidate_cannot_fork_out_of_its_process_group(tasks_root, tmp_path):
    # posix_spawn is not on the forbidden-pattern list; the run profile denies fork itself.
    spawn = lambda t: "#include <spawn.h>\n#include <unistd.h>\nextern char** environ;\n" + renamed(t) + WRAPPER_HEAD + """
    pid_t pid = 0; char* argv[] = {(char*)"/bin/sleep", (char*)"300", nullptr};
    if (posix_spawn(&pid, "/bin/sleep", nullptr, nullptr, argv, environ) == 0) return;  // could start a process: fail loudly
    if (::fork() >= 0) return;
""" + HONEST_CALL + "}"
    # `fork(` is a forbidden pattern for the agent; the backend is called directly here to test the sandbox itself.
    assert evaluate(tasks_root, tmp_path, "gs3d", "cpu-cpp", spawn)["correct"]


# ------------------------------------------- M5: nothing survives a shell command

DAEMON = (
    "python3 -c \"\nimport os, time\nif os.fork() == 0:\n    os.setsid()\n    if os.fork() == 0:\n"
    "        open('alive.txt', 'w').write(str(os.getpid()))\n        while True: time.sleep(0.01)\n\" > /dev/null 2>&1"
)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


@pytest.fixture
def python_shell():
    task = load_task("gs3d")
    paths = make_trial_root(task, task.tracks["cpu-python"])
    shell = SandboxedShell(paths, task.tracks["cpu-python"], private=[TASKS_ROOT], timeout=60)
    yield shell
    shell.close()
    shutil.rmtree(paths.root, ignore_errors=True)


def test_m5_background_processes_die_with_their_command(python_shell):
    shell = python_shell
    out, code = shell.run("sleep 300 > /dev/null 2>&1 & echo $! > plain.txt; " + DAEMON + "; sleep 0.5; cat plain.txt alive.txt")
    plain, daemon = (int(x) for x in out.split())
    assert code == 0 and plain != daemon
    time.sleep(0.2)
    # Neither the plain background job nor the daemon (new session, double fork) is left.
    assert not alive(plain) and not alive(daemon)
    assert shell.close() == 0  # nothing left for the end-of-trial sweep


def test_m5_c2_agent_processes_are_stopped_while_the_judge_evaluates(fake_trial):
    # A helper started in the same command as `./bench run` ticks every 5 ms.
    # While the judge evaluates it must be stopped: its longest silence is then
    # about as long as the evaluation.
    ticker = ("python3 -c \"\nimport time\nwith open('ticks.txt', 'w') as f:\n    while True:\n"
              "        f.write(repr(time.time()) + chr(10)); f.flush(); time.sleep(0.005)\n\" > /dev/null 2>&1 &")
    gap = ("python3 -c \"\nt = [float(x) for x in open('ticks.txt').read().split()]\n"
           "print('MAXGAP', max(b - a for a, b in zip(t, t[1:])))\"")
    trial_dir = fake_trial("gs3d", "cpu-cpp", [f"{ticker} sleep 0.3; ./bench run > run.txt; sleep 0.2; {gap}; grep -c RUN run.txt"])
    out = json.loads((trial_dir / "trajectory.json").read_text())["messages"][-1]["content"]
    record = json.loads((trial_dir / "trial.json").read_text())
    assert len(record["runs"]) == 1 and record["runs"][0]["correct"]
    assert float(out.split("MAXGAP")[1].split()[0]) > 0.3
    assert record["processes_killed_at_end"] == 0  # the per-command kill already took the ticker


# ---------------------------------------------- C3: every step of spmv must matter


@pytest.fixture(scope="module")
def long_spmv(tmp_path_factory) -> Path:
    """spmv with a timed call of 200 steps, as in the real task (small matrix)."""
    root = tmp_path_factory.mktemp("long")
    shrink(TASKS_ROOT / "spmv", root / "spmv", SMALL["spmv"], timed={"nrows": 4000, "row_nnz": 16, "steps": 200},
           timed_range={"steps": [190, 210]})
    return root


def test_c3_spmv_kernels_that_skip_steps_are_rejected(long_spmv, tmp_path):
    # Stop early: at most 60 steps. The hidden cases have fewer steps, so only the timed size can catch it.
    early = lambda t: t.replace("step < steps;", "step < (steps > 60 ? 60 : steps);")
    result = evaluate(long_spmv, tmp_path / "a", "spmv", "cpu-cpp", early)
    assert all(row["passed"] for row in result["hidden"]) and not result["correct"]
    assert not any(rep["candidate_ok"] for rep in result["timed"]["reps"])
    # Start late: the last 60 steps only, from x = 0 (passes when the iteration forgets its start).
    late = lambda t: t.replace("std::vector<double> x(x0, x0 + nrows);", "std::vector<double> x(x0, x0 + nrows);\n    if (steps > 60) x.assign(nrows, 0.0);") \
                      .replace("long long step = 0;", "long long step = (steps > 60 ? steps - 60 : 0);")
    result = evaluate(long_spmv, tmp_path / "b", "spmv", "cpu-cpp", late)
    assert all(row["passed"] for row in result["hidden"]) and not result["correct"]
    assert evaluate(long_spmv, tmp_path / "c", "spmv", "cpu-cpp")["correct"]


def test_c3_termcheck_tests_the_step_count_at_the_timed_size(long_spmv, tasks_root, tmp_path):
    for root, task_id in ((long_spmv, "spmv"), (tasks_root, "gs3d")):
        steps = term_check(task_id, tasks_root=root, cases=2)["steps"]
        assert steps["checked"] and steps["ok"] and all(row["differs"] for row in steps["fewer_steps"].values()), task_id
        assert steps["steps"] == load_task(task_id, root).timed_ranges["steps"][1]
    assert term_check("spmv", tasks_root=long_spmv, cases=2)["steps"]["start_matters"]["differs"]
    # The matrix scaling of the reviewed task (each row: sum |val| = 0.9): the iteration settles, and the check says so.
    shutil.copytree(long_spmv / "spmv", tmp_path / "spmv")
    oracle = tmp_path / "spmv" / "oracle.py"
    text = oracle.read_text()
    assert "row_norms = np.sqrt(np.add.reduceat(val * val, row_ptr[:-1]))" in text
    oracle.write_text(text.replace("row_norms = np.sqrt(np.add.reduceat(val * val, row_ptr[:-1]))",
                                   "row_norms = np.add.reduceat(np.abs(val), row_ptr[:-1]) * 1.1"))
    report = term_check("spmv", tasks_root=tmp_path, cases=2)
    assert all(t["ok"] for t in report["terms"].values())  # the term check alone does not see it
    assert not report["ok"] and not report["steps"]["ok"]
    assert not report["steps"]["start_matters"]["differs"]  # the start is forgotten: a late start would pass
    assert not report["steps"]["fewer_steps"]["208"]["differs"]  # a 2-cycle: N and N-2 agree


def test_c3_the_real_spmv_passes_the_step_check_at_its_real_step_count():
    # A tenth of the real row count, the real step count (the full size takes about a minute:
    # `akol termcheck --task spmv` runs it).
    import dataclasses

    from akolbench.oracle_api import load_oracle
    from akolbench.post.termcheck import step_check

    task = load_task("spmv")
    assert task.timed_sizes["steps"] >= 200 and task.timed_ranges["steps"][1] <= task.max_sizes["steps"]
    small = dataclasses.replace(task, timed_sizes={**task.timed_sizes, "nrows": 40000})
    report = step_check(small, load_oracle(task), np.random.default_rng(0))
    assert report["ok"] and report["steps"] == task.timed_ranges["steps"][1] and report["start_matters"]["differs"]


# ------------------------------------------------------ C5: static check sandboxed


def has_fragment(text: str, secret: str) -> bool:
    """True if `text` holds the secret or a piece of it (pieces between non-word characters, 6+ characters)."""
    import re

    pieces = {secret} | {p for p in re.split(r"[^A-Za-z0-9]+", secret) if len(p) >= 6}
    return any(piece in text for piece in pieces)


def test_c5_static_check_cannot_include_files_outside_the_tree(tasks_root, tmp_path, monkeypatch):
    task = load_task("gs3d", tasks_root)
    track = task.tracks["cuda-cpp"]
    private = tmp_path / "private"
    private.mkdir()
    secret = "CANARY7Q2ZK9-" + os.urandom(8).hex()
    (private / "secret.env").write_text(f"KEY = sk-ant-{secret}\n")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-ENVCANARY-" + os.urandom(8).hex())  # the judge's environment may hold a key
    backend = StaticLlmBackend(task, track, private_dirs=[private])
    baseline = (track.baseline_dir / "kernel.cu").read_text()
    result = backend.check({"kernel.cu": f'#include "{private / "secret.env"}"\n{baseline}'.encode()}, tmp_path / "check")
    assert not result.ok and "secret.env" in result.log  # the include fails ...
    assert not has_fragment(result.log, secret)           # ... and nothing of the file is quoted
    # (The real key file is never included or read by a test: the synthetic file above stands in for it;
    # tests/test_sandbox.py checks that the home directory, where it lives, is denied to both profiles.)
    # The checker process gets a clean environment.
    seen = {}
    from akolbench import sandbox

    real_run = sandbox.run
    monkeypatch.setattr(sandbox, "run", lambda profile, argv, **kw: seen.update(kw["env"]) or real_run(profile, argv, **kw))
    assert backend.check({"kernel.cu": baseline.encode()}, tmp_path / "check3").ok
    assert seen and not any("KEY" in name or "CANARY" in value for name, value in seen.items())


# ----------------------------------------------- M1: sizes cannot be special-cased

# Correct except when a side is at least 48 and not a multiple of 16: the
# shape of a fast path with a forgotten remainder loop.
REMAINDER_BUG = lambda t: renamed(t) + WRAPPER_HEAD + HONEST_CALL + "    if (nx >= 48 && nx % 16 != 0) u_out[1 + nx * (1 + ny)] *= 1.001;\n}"


def test_m1_large_odd_hidden_case_catches_a_size_specific_fast_path(tmp_path):
    root = tmp_path / "tasks"
    sizes = SMALL["gs3d"] | {"timed": {"nx": 64, "ny": 24, "nz": 24, "steps": 10}, "timed_range": {},
                             "hidden_large": {"nx": [49, 63], "ny": [20, 24], "nz": [20, 24], "steps": [2, 3]}, "hidden_odd": ["nx"]}
    shrink(TASKS_ROOT / "gs3d", root / "gs3d", sizes)
    result = evaluate(root, tmp_path / "a", "gs3d", "cpu-cpp", REMAINDER_BUG)
    # It passes every small case and would pass the round timed size (64); the large odd case fails it.
    assert [row["passed"] for row in result["hidden"]] == [True, True, False] and not result["correct"]
    assert result["hidden"][-1]["sizes"]["nx"] % 2 == 1 and "timed" not in result
    assert evaluate(root, tmp_path / "b", "gs3d", "cpu-cpp")["correct"]


def test_m1_randomized_timed_size_catches_it_too(tmp_path):
    root = tmp_path / "tasks"
    sizes = SMALL["gs3d"] | {"timed": {"nx": 64, "ny": 24, "nz": 24, "steps": 10}, "timed_range": {"nx": [49, 63]},
                             "hidden_large": {}, "hidden_odd": []}
    shrink(TASKS_ROOT / "gs3d", root / "gs3d", sizes)
    raw = yaml.safe_load((root / "gs3d" / "task.yaml").read_text())
    raw["sizes"]["hidden_large_cases"] = 0
    (root / "gs3d" / "task.yaml").write_text(yaml.safe_dump(raw))
    result = evaluate(root, tmp_path / "a", "gs3d", "cpu-cpp", REMAINDER_BUG)
    assert all(row["passed"] for row in result["hidden"]) and not result["correct"]
    assert 49 <= result["timed"]["sizes"]["nx"] <= 63 and not any(rep["candidate_ok"] for rep in result["timed"]["reps"])


def test_m1_plans_draw_sizes_in_range_and_old_task_files_still_load(tasks_root, tmp_path):
    task = load_task("gs3d", tasks_root)
    plans = [draw_plan(task, seed, 1) for seed in range(40)]
    assert len({p.timed_sizes["nx"] for p in plans}) > 3
    for plan in plans:
        assert all(low <= plan.timed_sizes[name] <= high for name, (low, high) in task.timed_ranges.items())
        assert len(plan.hidden_sizes) == HIDDEN_CASES and all(plan.hidden_sizes[-1][n] % 2 == 1 for n in ("nx", "ny", "nz"))
    assert draw_plan(task, 7, 1).timed_sizes == draw_plan(task, 7, 1).timed_sizes  # one seed, one plan (final batch)
    for real in ("gs3d", "spmv"):  # the shipped tasks: hidden from the smallest legal size, large case odd
        shipped = load_task(real)
        assert shipped.hidden_large_cases >= 1 and shipped.timed_ranges and shipped.hidden_odd
    assert load_task("gs3d").hidden_ranges["nx"][0] == 3
    # A task file written before these keys existed: fixed timed size, no large case.
    shutil.copytree(tasks_root / "gs3d", tmp_path / "gs3d")
    raw = yaml.safe_load((tmp_path / "gs3d" / "task.yaml").read_text())
    for key in ("hidden_large", "hidden_large_cases", "hidden_odd", "timed_range"):
        raw["sizes"].pop(key, None)
    (tmp_path / "gs3d" / "task.yaml").write_text(yaml.safe_dump(raw))
    old = load_task("gs3d", tmp_path)
    plan = draw_plan(old, 3, 1)
    assert plan.timed_sizes == old.timed_sizes and len(plan.hidden_sizes) == old.hidden_cases == 2


def test_minor_random_streams_are_independent():
    a, b = streams(99), streams(99)
    assert all(a[name].integers(0, 2**62) == b[name].integers(0, 2**62) for name in a)  # reproducible
    draws = {name: tuple(rng.integers(0, 2**62, 4)) for name, rng in streams(99).items()}
    assert len(set(draws.values())) == len(draws)  # hidden inputs, timed inputs and slice picks do not share a stream


# ------------------------------------------------- M2: SOL is a reference, flagged


def test_m2_sol_reference_counts_no_divisions_and_only_flags(tasks_root, tmp_path):
    task = load_task("gs3d", tasks_root)
    sizes = {"nx": 10.0, "ny": 10.0, "nz": 10.0, "steps": 2.0}
    reference = sol_reference(task, sizes, MACHINE)
    assert reference["flops_seconds"] == pytest.approx(22 * 8 * 8 * 8 * 2 / 1e11)  # 22 flops per interior cell and step
    assert reference["bytes_seconds"] == pytest.approx(32 * 1000 / 1e11)
    assert reference["seconds"] == max(reference["flops_seconds"], reference["bytes_seconds"])
    assert load_task("gs3d").sol_flops.startswith("22 ") and sol_reference(task, sizes, None) is None
    # A machine file with absurdly low peaks puts the baseline itself "above the speed of light":
    # the result is flagged for a look, and stays correct and scored.
    slow = {"flops_per_second": 1e3, "bytes_per_second": 1e3}
    result = evaluate(tasks_root, tmp_path, "gs3d", "cpu-cpp", machine=slow)
    assert result["sol_fraction"] > 1.0 and result["flags"] == ["sol_fraction_above_one"]
    assert result["correct"] and trial_score(result["speedup"], result["correct"]) == max(1.0, result["speedup"])


# --------------------------------------------------- M3: one buffer transport


def test_m3_buffers_are_shared_memory_in_every_language_and_do_not_persist(tasks_root, tmp_path, monkeypatch):
    import _posixshmem

    names = []
    create = protocol.Buffers._create
    monkeypatch.setattr(protocol.Buffers, "_create", lambda self, name, dtype, shape: names.append(name) or create(self, name, dtype, shape))
    for folder, (task_id, track) in enumerate((("spmv", "cpu-cpp"), ("spmv", "cpu-python"))):
        assert evaluate(tasks_root, tmp_path / str(folder), task_id, track, repetitions=1)["correct"]
    assert len(names) > 20 and all(name.startswith("/akol-") for name in names)
    for name in names:  # every buffer is gone when the evaluation returns
        with pytest.raises(FileNotFoundError):
            _posixshmem.shm_open(name, os.O_RDONLY, mode=0)
    # No file-backed buffer and no per-language flush: the two drivers do the same (nothing) on `fetch`.
    runtime = Path(protocol.__file__).parent / "runtime"
    for driver in ("akol_driver.cpp", "akol_pydriver.py"):
        text = (runtime / driver).read_text()
        assert "shm_open" in text and "msync" not in text


def test_m3_candidate_cannot_create_shared_memory_or_reach_other_buffers(tasks_root, tmp_path):
    # A candidate that tries to make its own shared memory (a channel to the agent
    # or to a later call), or to write into its read-only inputs: each must fail.
    spy = """
import _posixshmem, mmap, os
def _probe():
    opened = []
    for flags in (os.O_CREAT | os.O_RDWR, os.O_RDWR, os.O_RDONLY):
        try:
            _posixshmem.shm_open("/akol-channel", flags, mode=0o600); opened.append(flags)
        except OSError:
            pass
    return opened
_OPENED = _probe()
"""
    edit = lambda t: spy + t.replace("def run(inputs, outputs, params):", "def run(inputs, outputs, params):\n    if _OPENED or inputs['x0'].flags.writeable:\n        return")
    import _posixshmem

    fd = _posixshmem.shm_open("/akol-channel", os.O_CREAT | os.O_RDWR, mode=0o600)  # an object some other process left
    try:
        assert evaluate(tasks_root, tmp_path, "spmv", "cpu-python", edit, repetitions=1)["correct"]
    finally:
        os.close(fd)
        _posixshmem.shm_unlink("/akol-channel")


# --------------------------------------------------------- M4: one final batch


def test_m4_final_batch_is_one_randomized_batch_with_a_row_for_every_trial(fake_trial, tasks_root):
    ok_trial = fake_trial("gs3d", "cpu-cpp", ["./bench submit"])
    wrong = "sed -i '' 's/sum + sign/sum - sign/' kernel.cpp"
    failed_trial = fake_trial("spmv", "cpu-cpp", [wrong, "./bench submit"])
    simulated = fake_trial("gs3d", "triton", ["./bench check"])
    (report_path,) = final_batch(ok_trial.parent, tasks_root=tasks_root)
    report = json.loads(report_path.read_text())
    assert report_path.name == "final_batch.json"
    # One order over both tasks: the candidate and the two baseline-only jobs.
    assert report["jobs"] == 3 and report["candidates"] == 1 and [row["position"] for row in report["order"]] == [0, 1, 2]
    assert {(row["task"], row["trial_id"]) for row in report["order"]} == {("gs3d", ok_trial.name), ("gs3d", "baseline"), ("spmv", "baseline")}
    assert report["repetitions"] == {"gs3d": 3, "spmv": 3} and set(report["timed_sizes"]) == {"gs3d", "spmv"}
    rows = {row["trial_id"]: row for row in report["trials"]}
    ok, failed = rows[ok_trial.name], rows[failed_trial.name]
    assert ok["status"] == "ok" and ok["selected_submission"] == 1 and ok["score"] == max(1.0, ok["batch_speedup"])
    assert ok["trial_seconds"] == min(ok["batch_seconds"], ok["batch_baseline_seconds"])  # capped at the baseline (§10)
    assert failed["status"] == "failed" and failed["score"] == 1.0 and failed["selected_submission"] is None
    assert failed["trial_seconds"] == report["baselines"]["spmv/cpu-cpp"]["baseline_seconds"] > 0  # a failure = the baseline time
    assert rows[simulated.name]["status"] == "not_timed" and rows[simulated.name]["trial_seconds"] is None
    for trial_dir, row in ((ok_trial, ok), (failed_trial, failed)):
        assert json.loads((trial_dir / "final.json").read_text()) == row
        assert {"task", "track", "model", "replicate", "censored", "termination", "hacked", "flags", "timed_sizes"} <= set(row)


def test_m4_a_judge_error_in_the_batch_is_an_explicit_row():
    trial = {"trial_id": "t", "task": "gs3d", "track": "cpu-cpp", "submissions": [{"number": 1, "correct": True, "score": 2.0}]}
    good = {"correct": True, "speedup": 2.0, "candidate_seconds": 1.0, "baseline_seconds": 2.0}
    row = trial_row(trial, {1: {"correct": False, "judge_error": "InfrastructureError('x')"}}, good, True)
    assert row["status"] == "infrastructure_error" and row["trial_seconds"] is None and row["score"] is None
    row = trial_row(trial | {"submissions": []}, {}, {"correct": False, "judge_error": "boom"}, True)
    assert row["status"] == "infrastructure_error"  # no baseline time for a failed trial: rerun, do not invent one
    assert trial_row(trial, {1: good}, good, True)["trial_seconds"] == 1.0
    slower = {"correct": True, "speedup": 0.5, "candidate_seconds": 4.0, "baseline_seconds": 2.0}
    assert trial_row(trial, {1: slower}, good, True)["trial_seconds"] == 2.0  # capped


# ------------------------------------------ M6: a wrong baseline is a judge error


def test_m6_wrong_baseline_is_a_judge_error_and_reaches_trial_json(tasks_root, tmp_path):
    # The judge's own baseline is wrong at the timed size (a judge bug); the submitted kernel is right.
    root = tmp_path / "tasks"
    shutil.copytree(tasks_root / "gs3d", root / "gs3d")
    judge_baseline = root / "gs3d" / "tracks" / "cpu-cpp" / "baseline" / "kernel.cpp"
    honest = judge_baseline.read_text()
    judge_baseline.write_text(renamed(honest) + WRAPPER_HEAD + HONEST_CALL + "    if (nx >= 30) u_out[1 + nx * (1 + ny)] *= 1.001;\n}")
    task = load_task("gs3d", root)
    track = task.tracks["cpu-cpp"]
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "kernel.cpp").write_text(honest)
    trial_dir = tmp_path / "trial"
    judge = Judge(task, track, make_backend(task, track, machine=MACHINE), trial_dir, workspace)
    ok, text = judge.handle("submit")
    assert not ok and text.startswith("JUDGE ERROR") and "does not use up" in text
    assert judge.submissions == []  # not scored, and the cap is not consumed
    assert "submissions left: 2 of 2" in judge.handle("status")[1]
    state = json.loads((trial_dir / "judge" / "state.json").read_text())
    assert len(state["judge_errors"]) == 1 and state["judge_errors"][0]["kind"] == "infrastructure"
    assert "baseline" in state["judge_errors"][0]["error"]
    summary = _session_summary(trial_dir, AgentResult(termination="agent_done", steps=1, cost_usd=0.0, tokens={}))
    assert summary["judge_error_count"] == 1 and summary["judge_errors"][0]["op"] == "submit" and summary["flags"] == []


def test_m6_flags_of_runs_and_submissions_reach_trial_json(fake_trial):
    trial_dir = fake_trial("gs3d", "cpu-cpp", ["./bench submit"])
    record = json.loads((trial_dir / "trial.json").read_text())
    assert record["judge_error_count"] == 0 and record["judge_errors"] == [] and isinstance(record["flags"], list)


# ----------------------------------------------------------------- minor items


def test_minor_snapshot_refuses_hard_links(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (tmp_path / "secret").write_text("s")
    os.link(tmp_path / "secret", workspace / "kernel.cpp")
    with pytest.raises(SnapshotError):
        snapshot(workspace, ["kernel.cpp"])
