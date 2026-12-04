"""Regression tests for Astra's review of v2-fix
(reviews/review_overnight_harness_astra.md, section 2, items 1-8).

Each test names the item it reproduces (a1 = item 1, ...). Each failed
against the tree as reviewed (checked against a copy taken before these
fixes), unless its comment says it holds a behaviour that was already right.
No test reads ~/ant.env or calls a model.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import SMALL, shrink

from akolbench import protocol
from akolbench.backends import InfrastructureError, Plan, draw_plan, make_backend, streams
from akolbench.backends import local_cpu
from akolbench.judge import Judge
from akolbench.post.final_batch import trial_row
from akolbench.protocol import CandidateError
from akolbench.taskspec import TASKS_ROOT, load_task
from akolbench.trial import _excluded_seconds

MACHINE = {"flops_per_second": 1e11, "bytes_per_second": 1e11}


def evaluate(tasks_root, call_dir, task_id, track_name, edit=None, repetitions=1, seed=31337, plan=None, backend=None):
    task = load_task(task_id, tasks_root)
    track = task.tracks[track_name]
    sources = {name: (track.baseline_dir / name).read_bytes() for name in track.editable}
    if edit:
        name = track.editable[0]
        sources[name] = edit(sources[name].decode()).encode()
    backend = backend or make_backend(task, track, machine=MACHINE)
    return backend.evaluate(sources, call_dir, plan or draw_plan(task, seed, repetitions))


def with_oracle(backend, **replace):
    real = backend.oracle
    fields = {k: getattr(real, k) for k in dir(real) if not k.startswith("__")}
    backend.oracle = types.SimpleNamespace(**{**fields, **replace})
    return backend


def judge_for(tasks_root, tmp_path, task_id, track_name, kernel_text, **oracle):
    task = load_task(task_id, tasks_root)
    track = task.tracks[track_name]
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / track.editable[0]).write_text(kernel_text)
    backend = with_oracle(make_backend(task, track, machine=MACHINE), **oracle)
    return Judge(task, track, backend, tmp_path / "trial", workspace), tmp_path / "trial"


# ------------------------------------- a1: hidden-case hook failures, through submit

def raises_on_wrong_output(case, outputs):
    if not np.allclose(outputs["x_out"], case.reference["x_out"], rtol=1e-6, atol=1e-9):
        raise OverflowError("the rule cannot rebuild this output")
    return True, {}


def always_raises(case, outputs):
    raise OverflowError("a broken rule")


def spmv_kernel(tasks_root, doubled=False):
    text = (load_task("spmv", tasks_root).tracks["cpu-cpp"].baseline_dir / "kernel.cpp").read_text()
    return text.replace("x_out[i] = sum + sign * beta * b[i];", "x_out[i] = 2.0 * sum + sign * beta * b[i];", 1) if doubled else text


def test_a1_a_hook_failure_on_the_candidate_only_is_a_wrong_submission(tasks_root, tmp_path):
    judge, trial_dir = judge_for(tasks_root, tmp_path, "spmv", "cpu-cpp", spmv_kernel(tasks_root, doubled=True),
                                 check=raises_on_wrong_output)
    ok, text = judge.handle("submit")
    assert ok and not text.startswith("JUDGE ERROR")
    assert len(judge.submissions) == 1 and judge.submissions[0]["correct"] is False  # it counts: a wrong answer
    stored = json.loads((trial_dir / "judge" / "submissions" / "01" / "result.json").read_text())
    assert all(row.get("baseline_validated") for row in stored["hidden"] if row["error"] == "wrong")


def test_a1_a_hook_that_also_fails_the_baseline_is_a_judge_error(tasks_root, tmp_path):
    judge, trial_dir = judge_for(tasks_root, tmp_path, "spmv", "cpu-cpp", spmv_kernel(tasks_root), check=always_raises)
    ok, text = judge.handle("submit")
    assert not ok and text.startswith("JUDGE ERROR") and judge.submissions == []  # no cap used
    state = json.loads((trial_dir / "judge" / "state.json").read_text())
    assert state["judge_errors"][0]["kind"] == "infrastructure" and "hidden case" in state["judge_errors"][0]["error"]


# ------------------------------------- a2: one absolute deadline for the request

SLOW_REPLIER = """
import sys, time
for line in sys.stdin:
    time.sleep(0.3)
    print("done", flush=True)
"""


def test_a2_many_slow_successful_replies_cannot_outlast_the_deadline(tmp_path):
    # A child that answers every request correctly, 0.3 s late. The overhead
    # measurement makes 20 round trips with one timeout each (30 s): before,
    # nothing bounded their sum. With a deadline 1 s away, it must stop near 1 s.
    child = protocol.Child.__new__(protocol.Child)
    child.buffers, child.fetch, child.pending, child.paused, child.last_stop_seconds = None, False, b"", False, None
    child.process = subprocess.Popen([sys.executable, "-c", SLOW_REPLIER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     start_new_session=True)
    # Production candidate children read the request deadline through
    # `deadline_source` (a function over the backend's `_deadline`), never
    # `child.deadline` (review overnight 2, #6): the test uses that path.
    child.deadline = None
    holder = types.SimpleNamespace(deadline=time.monotonic() + 1.0)
    child.deadline_source = lambda: holder.deadline
    started = time.monotonic()
    try:
        with pytest.raises(CandidateError) as caught:
            child.overhead(30.0)
        assert caught.value.kind in ("deadline", "timeout")
        assert time.monotonic() - started < 2.0
    finally:
        os.killpg(child.process.pid, signal.SIGKILL)
        child.process.wait()


def test_a2_candidate_children_follow_the_backends_current_deadline(tasks_root, tmp_path, monkeypatch):
    # The wiring the test above relies on: `_child` gives a candidate child a
    # deadline_source that reads the backend's deadline at each wait; the
    # judge-owned baseline child gets none.
    made = []
    monkeypatch.setattr(local_cpu, "Child", lambda **kwargs: made.append(types.SimpleNamespace(deadline=None, deadline_source=None)) or made[-1])
    task = load_task("spmv", tasks_root)
    backend = make_backend(task, task.tracks["cpu-cpp"], machine=MACHINE)
    cand = backend._child(tmp_path / "tree", tmp_path / "scratch", tmp_path / "io")
    base = backend._child(tmp_path / "btree", tmp_path / "bscratch", tmp_path / "bio", candidate=False)
    backend._deadline = 123.0
    assert cand.deadline_source() == 123.0
    backend._deadline = None
    assert cand.deadline_source() is None and base.deadline_source is None


class _FailingBackend:
    name = "local-cpu"

    def evaluate(self, sources, call_dir, plan):
        time.sleep(0.4)
        error = InfrastructureError("the machine was busy")
        error.queue_seconds = 0.4
        raise error

    def check(self, sources, call_dir):
        raise AssertionError("not used")


def test_a2_a_judge_error_after_a_lock_wait_is_left_out_of_the_agents_time(tasks_root, tmp_path, monkeypatch):
    task = load_task("spmv", tasks_root)
    track = task.tracks["cpu-cpp"]
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "kernel.cpp").write_text(spmv_kernel(tasks_root))
    judge = Judge(task, track, _FailingBackend(), tmp_path / "trial", workspace)
    ok, text = judge.handle("run")
    assert not ok and text.startswith("JUDGE ERROR")
    rows = [json.loads(line) for line in (tmp_path / "trial" / "judge" / "events.jsonl").read_text().splitlines()]
    error = [row for row in rows if row["event"] == "judge_error"][0]
    assert error["lock_wait_seconds"] == pytest.approx(0.4) and error["excluded_seconds"] >= 0.4
    assert _excluded_seconds(tmp_path / "trial") >= 0.4
    # and the real lock: a wait that runs out carries its length
    monkeypatch.setattr(local_cpu, "MACHINE_LOCK", tmp_path / "judge.lock")
    holder = (tmp_path / "judge.lock").open("a")
    fcntl.flock(holder, fcntl.LOCK_EX)
    try:
        plan = draw_plan(task, 1, 1)
        plan.max_queue_seconds = 0.3
        with pytest.raises(InfrastructureError) as caught:
            make_backend(task, track, machine=MACHINE).evaluate({}, tmp_path / "call", plan)
        assert caught.value.queue_seconds >= 0.3
    finally:
        holder.close()


# ------------------------------------- a3: nothing private reaches the child

def two_regime_root(tmp_path):
    shrink(TASKS_ROOT / "gs3d", tmp_path / "tasks" / "gs3d", SMALL["gs3d"])
    path = tmp_path / "tasks" / "gs3d" / "task.yaml"
    raw = yaml.safe_load(path.read_text())
    raw["sizes"]["workloads"] = {"loud": {"nx": 18}, "quiet": {"nx": 22}}
    raw["scored_regimes"] = ["loud", "quiet"]
    path.write_text(yaml.safe_dump(raw))
    return tmp_path / "tasks"


def test_a3_child_visible_paths_are_opaque_and_regimes_run_in_random_order(tmp_path, monkeypatch):
    root = two_regime_root(tmp_path)
    task = load_task("gs3d", root)
    seen: list[str] = []
    real_load = protocol.Child.load
    monkeypatch.setattr(protocol.Child, "load", lambda self, case, folder, timeout: seen.append(str(folder)) or real_load(self, case, folder, timeout))
    # two seeds whose judge-side permutation differs
    orders = {}
    for seed in range(1, 50):
        orders.setdefault(tuple(streams(seed)["regime_physical_order"].permutation(2)), seed)
        if len(orders) == 2:
            break
    physical = {}
    for order, seed in orders.items():
        result = evaluate(root, tmp_path / f"call{seed}", "gs3d", "cpu-cpp", seed=seed)
        assert result["correct"], result.get("hidden")
        rows = result["regimes"]["rows"]
        assert [r["label"] for r in rows] == ["regime 1", "regime 2", "regime 3"]  # the feedback order is fixed
        assert [r["name"] for r in rows] == ["timed", "loud", "quiet"]
        physical[seed] = result["plan"]["regime_physical_order"]
        assert physical[seed] == [["loud", "quiet"][i] for i in order]
        # regime 1 runs at a random place among them too (review Astra 2, §2.3)
        assert sorted(r["physical_position"] for r in rows) == [1, 2, 3]
        assert [n for n in result["plan"]["physical_order"] if n != "timed"] == physical[seed]
    assert len({tuple(v) for v in physical.values()}) == 2
    assert seen
    for path in seen:
        name = Path(path).name
        assert re.fullmatch(r"[0-9a-f]{16}", name), path  # no "regime-loud", "hidden0", "timed", "determinism"
        assert not re.search(r"loud|quiet|regime|hidden|timed|determin|workload", path)


# ------------------------------------- a4: the clock and the verdict order

def test_a4_clock_starts_before_the_wakeup_and_verdicts_wait_for_both_calls(tasks_root, tmp_path, monkeypatch):
    events: list[str] = []
    real_killpg, real_clock = os.killpg, time.perf_counter

    def killpg(pgid, signum):
        if signum == signal.SIGCONT:
            events.append("resume")
        return real_killpg(pgid, signum)

    monkeypatch.setattr(os, "killpg", killpg)
    monkeypatch.setattr(protocol, "time", types.SimpleNamespace(perf_counter=lambda: events.append("clock") or real_clock(),
                                                                perf_counter_ns=time.perf_counter_ns, monotonic=time.monotonic,
                                                                sleep=time.sleep))
    real_timed = protocol.Child.timed_call

    def timed(self, case, rng, timeout, *, idle=None):
        events.append("T" if idle is not None else "call")  # T: a call of the paired timing
        return real_timed(self, case, rng, timeout, idle=idle)

    monkeypatch.setattr(protocol.Child, "timed_call", timed)
    task = load_task("spmv", tasks_root)
    backend = make_backend(task, task.tracks["cpu-cpp"], machine=MACHINE)
    real_check = getattr(backend.oracle, "check")
    with_oracle(backend, check=lambda case, outputs: events.append("V") or real_check(case, outputs))
    assert evaluate(tasks_root, tmp_path / "call", "spmv", "cpu-cpp", repetitions=2, backend=backend)["correct"]
    # every call: the clock is read before the child is woken
    for trace in re.split(r"\|(?:call|T)\|", "|" + "|".join(events) + "|")[1:]:
        steps = trace.split("|")
        assert "resume" in steps and steps[steps.index("resume") - 1] == "clock", steps[:6]
    paired = "".join(e for e in events if e in ("T", "V"))
    assert "TTVV" in paired and "TVT" not in paired  # no verdict between the two calls of a repetition


# ------------------------------------- a6: determinism evidence

def test_a6_a_failed_new_process_repeat_is_unknown_not_identical(tasks_root, tmp_path, monkeypatch):
    real_load = protocol.Child.load

    def load(self, case, folder, timeout):
        if Path(folder).parent.name == "repeat_io":
            raise CandidateError("crashed")
        return real_load(self, case, folder, timeout)

    monkeypatch.setattr(protocol.Child, "load", load)
    det = evaluate(tasks_root, tmp_path / "call", "spmv", "cpu-cpp")["determinism"]
    assert det["checked"] and det["new_process_repeat"]["bitwise_identical"] is None
    assert det["bitwise_identical"] is None and det["complete"] is False


def test_a6_an_exact_family_repeat_that_fails_leaves_the_case_failed(tasks_root, tmp_path, monkeypatch):
    task = load_task("spmv", tasks_root)
    backend = with_oracle(make_backend(task, task.tracks["cpu-cpp"], machine=MACHINE), exact_family=lambda case: True)
    plan = draw_plan(task, 31337, 1)
    last = len(plan.hidden_sizes)
    calls = {}
    real_timed = protocol.Child.timed_call

    def timed(self, case, rng, timeout, *, idle=None):
        calls[id(case)] = calls.get(id(case), 0) + 1
        if len(calls) == last and calls[id(case)] == 2:  # the repeat of the LAST hidden case
            raise CandidateError("crashed")
        return real_timed(self, case, rng, timeout, idle=idle)

    monkeypatch.setattr(protocol.Child, "timed_call", timed)
    result = evaluate(tasks_root, tmp_path / "call", "spmv", "cpu-cpp", plan=plan, backend=backend)
    assert result["hidden"][-1]["passed"] is False and result["hidden"][-1]["error"] == "crashed"
    assert not result["correct"] and "timed" not in result


def test_a6_a_raising_exact_family_marker_is_a_judge_error(tasks_root, tmp_path):
    task = load_task("spmv", tasks_root)

    def marker(case):
        raise KeyError("variant")

    backend = with_oracle(make_backend(task, task.tracks["cpu-cpp"], machine=MACHINE), exact_family=marker)
    with pytest.raises(InfrastructureError, match="exact_family"):
        evaluate(tasks_root, tmp_path / "call", "spmv", "cpu-cpp", backend=backend)


# ------------------------------------- a7: published numbers tell the score's story

def regime_result(pairs):
    rows = [{"speedup": b / c, "baseline_median_seconds": b, "candidate_median_seconds": c, "correct": True} for b, c in pairs]
    speedups = [r["speedup"] for r in rows]
    return {"correct": True, "speedup": speedups[0], "candidate_seconds": pairs[0][1], "baseline_seconds": pairs[0][0],
            "regimes": {"rows": rows, "speedups": speedups, "geometric_mean_speedup": float(np.exp(np.mean(np.log(speedups)))),
                        "min_speedup": min(speedups), "correct": True}}


def test_a7_trial_times_are_one_whole_trial_choice(tmp_path):
    # Astra's example: regime speedups 4 and 0.25 score 1 (geomean 1): the
    # trial is the starter in BOTH regimes, not the faster one per regime.
    trial = {"trial_id": "t", "task": "p7-sptrsv", "track": "cpu-cpp", "termination": "step_limit",
             "submissions": [{"number": 1, "correct": True, "score": 1.0}]}
    result = regime_result([(4.0, 1.0), (1.0, 4.0)])
    row = trial_row(trial, {1: result}, regime_result([(4.0, 4.0), (1.0, 1.0)]), True)
    assert row["score"] == pytest.approx(1.0)
    assert row["trial_seconds_per_regime"] == [4.0, 1.0] and row["trial_program"] == "starter"
    times = row["trial_seconds_per_regime"]
    implied = float(np.exp(np.mean(np.log([b / t for b, t in zip(row["batch_baseline_seconds_per_regime"], times)]))))
    assert implied == pytest.approx(row["score"])  # the published times give the published score
    assert row["best_of_both_seconds_per_regime"] == [1.0, 1.0]


def test_a7_flags_cover_every_scored_regime(tmp_path, monkeypatch):
    root = two_regime_root(tmp_path)
    original = getattr(local_cpu.LocalCpuBackend, "_flags", None)

    def flags(self, timed):
        if "physical_position" in timed:
            return ["seen_in_a_regime"]
        return original(self, timed) if original else []

    monkeypatch.setattr(local_cpu.LocalCpuBackend, "_flags", flags, raising=False)
    result = evaluate(root, tmp_path / "call", "gs3d", "cpu-cpp")
    assert result["correct"] and "seen_in_a_regime" in result["flags"]


def test_a7_first_correct_records_when_the_verdict_was_known(fake_trial):
    trial_dir = fake_trial("spmv", "cpu-cpp", ["./bench submit"])
    record = json.loads((trial_dir / "trial.json").read_text())
    entry = record["submissions"][0]
    assert entry["correct"] and entry["t_completed"] >= entry["t"] + entry["evaluation_seconds"] - 0.01
    first = record["progress"]["first_correct_submission"]
    assert first["seconds_from_start_to_verdict"] > first["seconds_from_start"]


# ------------------------------------- a8: the evaluator that ran is the one recorded

def test_a8_evaluator_identity_is_frozen_at_start_and_authoring_has_its_own_digest(tmp_path):
    shrink(TASKS_ROOT / "spmv", tmp_path / "tasks" / "spmv", SMALL["spmv"])
    root = tmp_path / "tasks"
    task = load_task("spmv", root)
    backend = make_backend(task, task.tracks["cpu-cpp"], machine=MACHINE)
    loaded = backend.evaluator_snapshot
    (task.root / "authoring").mkdir(exist_ok=True)
    (task.root / "authoring" / "timing_report.md").write_text("new numbers\n")
    result = evaluate(root, tmp_path / "a", "spmv", "cpu-cpp", backend=backend)
    assert result["evaluator"]["task_sha256"] == loaded["task_sha256"]  # a report is not the evaluator
    assert result["evaluator_on_disk"]["authoring_sha256"] != loaded["authoring_sha256"]
    assert not result.get("evaluator_changed_since_start")  # so a final batch does not refuse it
    oracle = task.root / "oracle.py"
    oracle.write_text(oracle.read_text() + "\n# edited while the judge runs\n")
    result = evaluate(root, tmp_path / "b", "spmv", "cpu-cpp", backend=backend)
    assert result["evaluator"] == loaded  # what ran: the oracle loaded at start
    assert result["evaluator_changed_since_start"] and result["evaluator_on_disk"]["task_sha256"] != loaded["task_sha256"]
