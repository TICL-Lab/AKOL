"""Regression tests for Astra's second review of the harness
(reviews/review_overnight_harness_astra2.md, section 2, defects 1-5; section 1
§2.3 and original #6).

Each test names the defect it reproduces (b1 = defect 1, ...; p3 = §2.3;
o6 = original #6). Each failed against the tree as reviewed (a copy taken
before these fixes), unless its comment says otherwise. No test reads
~/ant.env or calls a model.
"""

from __future__ import annotations

import json
import time
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import SMALL, shrink

from akolbench import protocol
from akolbench import trial as trial_module
from akolbench.backends import InfrastructureError, draw_plan, make_backend, streams
from akolbench.backends import local_cpu
from akolbench.judge import Judge, _guarded
from akolbench.oracle_api import load_oracle, make_case
from akolbench.post.final_batch import final_batch, trial_row
from akolbench.post.termcheck import hook_control
from akolbench.protocol import CandidateError
from akolbench.taskspec import TASKS_ROOT, load_task

MACHINE = {"flops_per_second": 1e11, "bytes_per_second": 1e11}
BETA = 'c.f("beta")'


def with_oracle(backend, **replace):
    real = backend.oracle
    fields = {k: getattr(real, k) for k in dir(real) if not k.startswith("__")}
    backend.oracle = types.SimpleNamespace(**{**fields, **replace})
    return backend


def starter(track):
    return (track.baseline_dir / track.editable[0]).read_bytes()


def make_judge(task, track, trial_dir, kernel: bytes, backend=None):
    workspace = trial_dir.parent.parent / f"ws-{trial_dir.name}"
    workspace.mkdir(parents=True)
    (workspace / track.editable[0]).write_bytes(kernel)
    return Judge(task, track, backend or make_backend(task, track, machine=MACHINE), trial_dir, workspace)


# ------------------------------------- b1: one immutable judged input tree


def test_b1_a_glue_change_and_restore_neither_reaches_the_build_nor_yields_an_eligible_trial(tmp_path):
    root = tmp_path / "tasks"
    shrink(TASKS_ROOT / "spmv", root / "spmv", SMALL["spmv"])
    task = load_task("spmv", root)
    track = task.tracks["cpu-cpp"]
    glue = track.judge_dir / "glue.cpp"
    original = glue.read_text()
    assert BETA in original
    study = tmp_path / "trials" / "study"
    trial_dir = study / "t1"
    judge = make_judge(task, track, trial_dir, starter(track))  # evaluator A is loaded here
    # A semantic change of the judge's glue during the session (B: beta doubled,
    # so a tree built from B is wrong for the starter and every candidate) ...
    glue.write_text(original.replace(BETA, "2.0 * " + BETA))
    try:
        ok, text = judge.handle("submit")
    finally:
        glue.write_text(original)  # ... restored before the final batch
    # The build used the bytes captured at start (A): a correct submission.
    # Before: B was copied into the tree; starter and candidate were both
    # wrong, and the request was a judge error.
    assert ok and not text.startswith("JUDGE ERROR"), text
    assert judge.submissions[0]["correct"]
    stored = json.loads((trial_dir / "judge" / "submissions" / "01" / "result.json").read_text())
    assert stored["evaluator_changed_since_start"] and stored["judged_inputs_sha256"]
    state = json.loads((trial_dir / "judge" / "state.json").read_text())
    (trial_dir / "trial.json").write_text(json.dumps({
        "trial_id": "t1", "task": "spmv", "track": "cpu-cpp", "termination": "step_limit",
        "submissions": state["submissions"], "evaluator": state["evaluator"], "evaluator_source": "judge snapshot"}))
    (path,) = final_batch(study, tasks_root=root, repetitions=2)
    row = json.loads(path.read_text())["trials"][0]
    # The session saw another evaluator on disk: not eligible, whatever the batch's own evaluator is.
    assert row["status"] == "infrastructure_error" and row["session_evaluator_changed"] == ["submission 01"]


SNAPSHOT = {"judge_code_sha256": "a", "task_sha256": "t", "track_sha256": "k", "authoring_sha256": "x"}
RESULT = {"correct": True, "speedup": 2.0, "candidate_seconds": 1.0, "baseline_seconds": 2.0}
BASELINE = {"correct": True, "baseline_seconds": 2.0}


def session(**more):
    return {"trial_id": "t", "task": "gs3d", "track": "cpu-cpp", "termination": "step_limit",
            "submissions": [{"number": 1, "correct": True, "score": 2.0, "speedup": 2.0}],
            "evaluator": SNAPSHOT, "evaluator_source": "judge snapshot", "batch_evaluator": SNAPSHOT,
            "session_evaluators": {1: SNAPSHOT}} | more


def test_b1_trial_row_refuses_a_changed_or_unverified_session():
    assert trial_row(session(), {1: RESULT}, BASELINE, True)["status"] == "ok"  # held before too
    # an observed evaluator change in the session (restored before the batch)
    changed = trial_row(session(session_evaluator_changed=["run 01"]), {1: RESULT}, BASELINE, True)
    assert changed["status"] == "infrastructure_error" and changed["session_evaluator_changed"] == ["run 01"]
    # a correct submission without a stored identity (before: 'unknown', let through)
    unknown = trial_row(session(session_evaluators={1: None}), {1: RESULT}, BASELINE, True)
    assert unknown["status"] == "infrastructure_error" and unknown["session_evaluator_unknown"] == [1]
    # no correct submission: the session's own identity is still required (before: never compared)
    failed = session(submissions=[{"number": 1, "correct": False, "score": 1.0}], session_evaluators={})
    assert trial_row(failed, {}, BASELINE, True)["status"] == "failed"
    for bad in ({"evaluator_source": "files on disk at trial end"}, {"evaluator": SNAPSHOT | {"task_sha256": "B"}}):
        row = trial_row(failed | bad, {}, BASELINE, True)
        assert row["status"] == "infrastructure_error" and row["session_evaluator"] in ("unverified", "different")


# ------------------------------------- b2: one absolute reply deadline


def slow(function, seconds):
    def wrapped(*args, **kwargs):
        time.sleep(seconds)
        return function(*args, **kwargs)

    return wrapped


def test_b2_slow_judge_work_with_a_fast_candidate_is_a_timely_judge_error(tasks_root, tmp_path):
    # The starter as candidate (fast); every reference takes 1 s (judge work).
    # The reply is due 4 s after the request arrives.
    task = load_task("spmv", tasks_root)
    track = task.tracks["cpu-cpp"]
    backend = make_backend(task, track, machine=MACHINE)
    with_oracle(backend, reference=slow(backend.oracle.reference, 1.0))
    judge = make_judge(task, track, tmp_path / "trials" / "s" / "t", starter(track), backend=backend)
    judge.reply_seconds, judge.post_reserve_seconds = 4.0, 0.5
    started = time.monotonic()
    ok, text = judge.handle("submit")
    elapsed = time.monotonic() - started
    # Before: the reference time ran the candidate's clock; the whole
    # evaluation ran (well over 10 s) and the submission was used up.
    assert elapsed < 6.0, elapsed
    assert not ok and text.startswith("JUDGE ERROR") and judge.submissions == []  # no cap used
    assert judge.judge_errors[0]["kind"] == "infrastructure" and "time limit" in judge.judge_errors[0]["error"]


def test_b2_the_starter_validation_loop_ends_at_the_reply_deadline(tasks_root, tmp_path):
    # A wrong candidate fails every hidden case; each oracle check takes 1 s,
    # so validating the starter on all of them would overrun the request.
    task = load_task("spmv", tasks_root)
    track = task.tracks["cpu-cpp"]
    backend = make_backend(task, track, machine=MACHINE)
    with_oracle(backend, check=slow(backend.oracle.check, 1.0))
    doubled = starter(track).decode().replace("x_out[i] = sum + sign * beta * b[i];",
                                              "x_out[i] = 2.0 * sum + sign * beta * b[i];", 1)
    judge = make_judge(task, track, tmp_path / "trials" / "s" / "t", doubled.encode(), backend=backend)
    judge.reply_seconds, judge.post_reserve_seconds = 4.0, 0.5
    started = time.monotonic()
    ok, text = judge.handle("submit")
    elapsed = time.monotonic() - started
    # Before: three candidate checks and three full starter validations
    # (6 s of checks) ran and the wrong submission was used up.
    assert elapsed < 5.5, elapsed
    assert not ok and text.startswith("JUDGE ERROR") and judge.submissions == []


def test_b2_post_evaluation_steps_follow_the_reply_deadline():
    failures: dict = {}
    out = _guarded(failures, "late", lambda: 1, deadline=time.monotonic() - 1.0)
    assert out == {"error": failures["late"]} and "reply deadline" in failures["late"]
    started = time.monotonic()
    _guarded(failures, "slow", lambda: time.sleep(5), deadline=time.monotonic() + 0.3)
    assert time.monotonic() - started < 2.0 and "timeout" in failures["slow"]


# ------------------------------------- b3: an incomplete pair checks the starter first


def pair_failing(monkeypatch, corrupt_starter: bool):
    real = protocol.Child.timed_call

    def timed(self, case, rng, timeout, *, idle=None):
        if idle is None:  # hidden cases and measurement calls: unchanged
            return real(self, case, rng, timeout, idle=idle)
        if self.deadline_source is not None:  # the candidate, in a timed repetition
            raise CandidateError("timeout")
        seconds, outputs, stable, idle_cpu = real(self, case, rng, timeout, idle=idle)
        if corrupt_starter:
            outputs = {name: value * 2.0 + 1.0 for name, value in outputs.items()}
        return seconds, outputs, stable, idle_cpu

    monkeypatch.setattr(protocol.Child, "timed_call", timed)


def test_b3_a_wrong_starter_before_a_failed_candidate_call_is_a_judge_error(tasks_root, tmp_path, monkeypatch):
    task = load_task("spmv", tasks_root)
    track = task.tracks["cpu-cpp"]
    plan = draw_plan(task, 3, 1)
    plan.order = ["baseline"]  # the starter returns first, then the candidate times out
    pair_failing(monkeypatch, corrupt_starter=True)
    backend = make_backend(task, track, machine=MACHINE)
    # Before: the pair ended at the timeout; the starter's wrong output was
    # never checked and the request was the candidate's failure.
    with pytest.raises(InfrastructureError, match="baseline"):
        backend.evaluate({track.editable[0]: starter(track)}, tmp_path / "call", plan)


def test_b3_a_valid_starter_before_a_failed_candidate_call_is_the_candidates_failure(tasks_root, tmp_path, monkeypatch):
    # Held before too: the starter's output is valid, so the timeout stays the candidate's.
    task = load_task("spmv", tasks_root)
    track = task.tracks["cpu-cpp"]
    plan = draw_plan(task, 3, 1)
    plan.order = ["baseline"]
    pair_failing(monkeypatch, corrupt_starter=False)
    result = make_backend(task, track, machine=MACHINE).evaluate({track.editable[0]: starter(track)}, tmp_path / "call", plan)
    assert result["timed"]["error"] == "timeout" and not result["correct"]


# ------------------------------------- b4: trial.json survives optional analysis


def test_b4_a_raising_extractor_at_trial_end_keeps_the_trial(fake_trial, monkeypatch):
    def broken(sources, starter):
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "a byte in a comment")

    monkeypatch.setattr(trial_module, "code_features", broken)
    trial_dir = fake_trial("spmv", "cpu-cpp", ["./bench submit"])
    record = json.loads((trial_dir / "trial.json").read_text())
    assert record["submissions"] and record["submissions"][0]["correct"]
    assert record["evaluator_source"] == "judge snapshot"
    assert record["post_trial_errors"]["final_workspace_code_features"] == "UnicodeDecodeError"
    assert record["progress"]["first_correct_submission"]  # the other optional fields are still there


def test_b4_a_hanging_or_broken_analysis_leaves_the_core_record(fake_trial, monkeypatch):
    monkeypatch.setattr(trial_module, "POST_TRIAL_STEP_SECONDS", 0.5, raising=False)
    monkeypatch.setattr(trial_module, "code_features", lambda sources, starter: time.sleep(5))
    started = time.monotonic()
    trial_dir = fake_trial("spmv", "cpu-cpp", ["./bench submit"])
    record = json.loads((trial_dir / "trial.json").read_text())
    assert "timeout" in record["post_trial_errors"]["final_workspace_code_features"]
    assert time.monotonic() - started < 60

    def summary(*args, **kwargs):
        raise MemoryError("analysis")

    monkeypatch.setattr(trial_module, "_measurement_summary", summary)
    trial_dir = fake_trial("spmv", "cpu-cpp", ["./bench submit"])
    record = json.loads((trial_dir / "trial.json").read_text())  # the core record was written first
    assert record["submissions"][0]["correct"] and record["post_trial_errors"] == {"measurement_summary": "MemoryError"}
    assert not list(trial_dir.glob(".trial.json*"))  # no temporary file left


# ------------------------------------- b5: the hook control needs real verdicts


def hook_cases(tasks_root):
    task = load_task("spmv", tasks_root)
    real = load_oracle(task)
    rng = np.random.default_rng(0)
    cases = [make_case(real, rng, {"nrows": 60, "row_nnz": 3, "steps": 2}) for _ in range(2)]
    return task, real, cases


def with_hook(real, hook):
    lax = types.SimpleNamespace(**{k: getattr(real, k) for k in dir(real) if not k.startswith("__")})
    lax.check = hook
    return lax


def test_b5_an_always_raising_hook_fails_the_negative_control(tasks_root):
    task, real, cases = hook_cases(tasks_root)
    assert hook_control(task, real, cases)["ok"] is True  # the real hook accepts the reference and rejects the wrong output

    def raises(case, outputs):
        raise OverflowError("a broken rule")

    report = hook_control(task, with_hook(real, raises), cases)
    # Before: `check_raised` came back as ok=False and was counted as a rejection.
    assert report["ok"] is False and report["rejected"] == 0 and report["check_raised"] > 0


def test_b5_a_reject_all_hook_fails_the_control(tasks_root):
    task, real, cases = hook_cases(tasks_root)
    report = hook_control(task, with_hook(real, lambda case, outputs: (False, {})), cases)
    # Before: rejecting the wrong output was all that was asked.
    assert report["ok"] is False and report["accepted_valid"] == 0


# ------------------------------------- p3: the scored call's place is random


def two_regime_root(tmp_path):
    shrink(TASKS_ROOT / "gs3d", tmp_path / "tasks" / "gs3d", SMALL["gs3d"])
    path = tmp_path / "tasks" / "gs3d" / "task.yaml"
    raw = yaml.safe_load(path.read_text())
    raw["sizes"]["workloads"] = {"loud": {"nx": 18}, "quiet": {"nx": 22}}
    raw["scored_regimes"] = ["loud", "quiet"]
    path.write_text(yaml.safe_dump(raw))
    return tmp_path / "tasks"


def test_p3_the_scored_call_is_not_always_timed_first(tmp_path):
    root = two_regime_root(tmp_path)
    task = load_task("gs3d", root)
    track = task.tracks["cpu-cpp"]
    places = {}
    for seed in (1, 3):  # the primary-position stream puts the scored call last (1) and first (3)
        expected = local_cpu.primary_position(streams(seed), 2) + 1
        result = make_backend(task, track, machine=MACHINE).evaluate({"kernel.cpp": starter(track)}, tmp_path / f"c{seed}",
                                                                     draw_plan(task, seed, 1))
        assert result["correct"]
        rows = result["regimes"]["rows"]
        assert [r["label"] for r in rows] == ["regime 1", "regime 2", "regime 3"]  # feedback order unchanged
        assert result["timed"]["physical_position"] == rows[0]["physical_position"] == expected
        assert result["plan"]["physical_order"].index("timed") + 1 == expected
        places[seed] = expected
    assert places == {1: 3, 3: 1}


def test_p3_a_candidate_that_dies_before_the_scored_call_is_not_correct(tmp_path, monkeypatch):
    root = two_regime_root(tmp_path)
    task = load_task("gs3d", root)
    track = task.tracks["cpu-cpp"]
    real = protocol.Child.timed_call

    def timed(self, case, rng, timeout, *, idle=None):
        if idle is not None and self.deadline_source is not None and case.sizes.get("nx") in (18, 22):
            raise CandidateError("crashed")  # the candidate dies in the first regime it meets
        return real(self, case, rng, timeout, idle=idle)

    monkeypatch.setattr(protocol.Child, "timed_call", timed)
    result = make_backend(task, track, machine=MACHINE).evaluate({"kernel.cpp": starter(track)}, tmp_path / "c",
                                                                 draw_plan(task, 1, 1))  # seed 1: scored call last
    assert not result["correct"] and result["timed"]["error"] == "crashed" and result["timed"]["not_run"]
    assert result["regimes"]["rows"][0]["error"] == "crashed"


# ------------------------------------- o6: the judge's log is redacted before it is written


def test_o6_an_interrupted_judge_start_leaves_a_redacted_log_and_no_process(tmp_path):
    fake = "sk-ant-api03-" + "Q" * 40  # not a key: credential-shaped text the judge prints in its traceback
    trial_dir = tmp_path / "trial"
    trial_dir.mkdir()
    with pytest.raises(RuntimeError, match="did not start"):
        trial_module._start_judge(fake, "cpu-cpp", trial_dir, tmp_path / "ws", tmp_path / "judge.sock", tmp_path,
                                  None, None)
    text = (trial_dir / "judge_stderr.txt").read_text()
    assert "Traceback" in text and "REDACTED" in text and fake not in text and "QQQQQQQQ" not in text
