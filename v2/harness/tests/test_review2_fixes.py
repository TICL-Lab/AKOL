"""Regression tests for the second independent harness review
(reviews/review_overnight_harness_1.md) and three earlier open findings of
reviews/harness_review_astra.md (#7 SpMV order, #8 calibration, #11 A/A).

Each test names the defect it reproduces (d1 = defect 1, ...; e7, e8, e11 =
earlier findings). Each failed against the harness as reviewed (checked
against a pristine copy). No test reads ~/ant.env or calls a model.
"""

import base64
import json
import os
import re
import shutil
import time
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

from akolbench import measurements, protocol
from akolbench.agents import AgentResult
from akolbench.backends import InfrastructureError, Plan, draw_plan, make_backend, streams
from akolbench.backends import local_cpu
from akolbench.judge import feedback
from akolbench.measurements import evaluator_version, progress_summary
from akolbench.oracle_api import Case, compare, load_oracle, verdict
from akolbench.post.final_batch import trial_row
from akolbench.scoring import regime_score
from akolbench.taskspec import TASKS_ROOT, V2_ROOT, load_task

from conftest import SMALL, shrink

MACHINE = {"flops_per_second": 1e11, "bytes_per_second": 1e11}


def evaluate(tasks_root, call_dir, task_id, track_name, edit=None, repetitions=2, seed=31337, plan=None, backend=None):
    task = load_task(task_id, tasks_root)
    track = task.tracks[track_name]
    sources = {name: (track.baseline_dir / name).read_bytes() for name in track.editable}
    if edit:
        name = track.editable[0]
        sources[name] = edit(sources[name].decode()).encode()
    backend = backend or make_backend(task, track, machine=MACHINE)
    return backend.evaluate(sources, call_dir, plan or draw_plan(task, seed, repetitions))


@pytest.fixture(scope="module")
def regime_root(tmp_path_factory):
    """gs3d with small sizes; `small` (nx 20) is a scored regime, `large` stays a measurement workload."""
    root = tmp_path_factory.mktemp("regime_tasks2")
    shrink(TASKS_ROOT / "gs3d", root / "gs3d", SMALL["gs3d"])
    path = root / "gs3d" / "task.yaml"
    raw = yaml.safe_load(path.read_text())
    raw["scored_regimes"] = ["small"]
    path.write_text(yaml.safe_dump(raw))
    return root


# ------------------------------------------- d1: real key shapes in redact

PREFIX = "sk-ant-api03-"


def real_shaped_key() -> str:
    # base64url body with '-' and '_' in it, ending in a short segment after a
    # '-' (the old rule windowed only that last segment).
    body = base64.urlsafe_b64encode(os.urandom(66)).decode().rstrip("=")
    body = body[:20] + "-" + body[20:40] + "_" + body[40:80] + "-Xy_9"
    return PREFIX + body


def test_d1_fragments_of_real_shaped_keys_are_redacted(monkeypatch):
    from akolbench.keys import redact, secret_body

    key = real_shaped_key()
    monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    body = key[len(PREFIX):]
    assert secret_body(key) == body and "-" in body and "_" in body
    # unprefixed fragments from the middle of the key, with '-' and '_' in them
    middle, across_dash, across_underscore = body[25:47], body[12:34], body[33:55]
    assert "-" in across_dash and "_" in across_underscore
    text = f"diag: {middle} | {across_dash} | {across_underscore} | tail {body[-14:]} | whole {key}"
    out = redact(text)
    windows = [body[i: i + 12] for i in range(len(body) - 11)]
    assert not any(w in out for w in windows), out
    assert key not in out and "[REDACTED-KEY-FRAGMENT]" in out


# ------------------------------- d2: regime tasks rank and time by score


def regime_entry(number, speedups, kind="submit", step=1, t=1.0):
    score = regime_score(speedups, True)
    geo = float(np.exp(np.mean(np.log(speedups))))
    return {"kind": kind, "number": number, "correct": True, "speedup": speedups[0], "score": score, "agent_step": step,
            "t": t, "elapsed": t, "regime_speedups": speedups, "regime_geometric_mean_speedup": geo}


def test_d2_incumbent_and_streak_follow_the_score_not_regime_1():
    # Submission 1: regime 1 fast (3x), regime 2 slow: score sqrt(3) = 1.73.
    # Submission 2: 2x in both regimes: score 2.0, regime-1 speedup only 2x.
    first, second = regime_entry(1, [3.0, 0.5], step=1, t=1.0), regime_entry(2, [2.0, 2.0], step=2, t=2.0)
    steps = [{"step": 1, "started": 0.0, "ended": 1.0}, {"step": 2, "started": 1.0, "ended": 2.0}]
    progress = progress_summary(per_step=steps, runs=[], submissions=[first, second], compactions=[], started=0.0)
    assert progress["incumbent"] == {"kind": "submit", "number": 2}
    assert progress["incumbent_score"] == pytest.approx(2.0) and progress["incumbent_speedup"] == pytest.approx(2.0)
    assert progress["no_improvement_streak"] == 0  # submission 2 improved the score
    assert progress["incumbent_regime1_speedup"] == pytest.approx(3.0)  # kept separately
    assert progress["best_submission_score"] == pytest.approx(2.0)


def test_d2_in_session_best_is_the_best_score_with_two_submissions(tmp_path):
    from akolbench.judge import Judge
    from akolbench.trial import _session_summary

    first, second = regime_entry(1, [3.0, 0.5]), regime_entry(2, [2.0, 2.0])
    (tmp_path / "judge").mkdir()
    (tmp_path / "judge" / "state.json").write_text(json.dumps({"checks": 0, "runs": [], "submissions": [first, second]}))
    summary = _session_summary(tmp_path, AgentResult(termination="agent_done", steps=2, cost_usd=0.0, tokens={}))
    assert summary["in_session_best_submission"] == 2 and summary["in_session_score"] == pytest.approx(2.0)
    judge = Judge.__new__(Judge)
    judge.submissions = [first, second]
    assert judge.best()["number"] == 2


def batch_result(regime_rows):
    rows = [{"speedup": b / c, "baseline_median_seconds": b, "candidate_median_seconds": c, "correct": True} for b, c in regime_rows]
    speedups = [r["speedup"] for r in rows]
    return {"correct": True, "speedup": speedups[0], "candidate_seconds": regime_rows[0][1], "baseline_seconds": regime_rows[0][0],
            "regimes": {"rows": rows, "speedups": speedups, "geometric_mean_speedup": float(np.exp(np.mean(np.log(speedups)))),
                        "min_speedup": min(speedups), "correct": True}}


def test_d2_final_json_times_are_per_regime_for_regime_tasks():
    trial = {"trial_id": "t", "task": "p7-sptrsv", "track": "cpu-cpp", "termination": "step_limit",
             "submissions": [{"number": 1, "correct": True, "score": 1.7}]}
    result = batch_result([(3.0, 1.0), (1.0, 2.0)])  # regime 1: 3x; regime 2: 0.5x
    baseline = batch_result([(3.0, 3.0), (1.0, 1.0)])
    row = trial_row(trial, {1: result}, baseline, True)
    assert row["status"] == "ok" and row["score"] == pytest.approx(np.sqrt(1.5))
    assert row["trial_seconds"] is None and row["batch_speedup"] is None and row["batch_seconds"] is None
    # one program for the whole trial (Astra #7): the candidate (geomean sqrt(1.5) > 1), in every regime
    assert row["trial_seconds_per_regime"] == [1.0, 2.0] and row["trial_program"] == "candidate"
    assert row["best_of_both_seconds_per_regime"] == [1.0, 1.0]  # the per-regime minimum, labelled apart
    assert row["batch_seconds_per_regime"] == [1.0, 2.0] and row["batch_baseline_seconds_per_regime"] == [3.0, 1.0]
    assert row["regime1_batch_speedup"] == pytest.approx(3.0) and "time_note" in row
    failed = trial_row(trial | {"submissions": []}, {}, baseline, True)
    assert failed["status"] == "failed" and failed["trial_seconds"] is None and failed["trial_seconds_per_regime"] == [3.0, 1.0]
    plain = trial_row(trial | {"task": "gs3d"}, {1: {"correct": True, "speedup": 2.0, "candidate_seconds": 1.0, "baseline_seconds": 2.0}},
                      {"correct": True, "baseline_seconds": 2.0}, True)
    assert plain["trial_seconds"] == 1.0 and "trial_seconds_per_regime" not in plain  # one-call tasks unchanged


# ----------------------------------------------- d3: a raising oracle hook


def hooked_backend(tasks_root, task_id, track_name, check):
    task = load_task(task_id, tasks_root)
    backend = make_backend(task, task.tracks[track_name], machine=MACHINE)
    real = backend.oracle
    fields = {k: getattr(real, k) for k in dir(real) if not k.startswith("__")}
    backend.oracle = types.SimpleNamespace(**{**fields, "check": check})  # replaces an oracle's own hook (spmv has one)
    return task, backend


# Raises only on output far from the reference: the baseline passes, a wrong candidate makes it raise.
def raises_on_wrong_output(case, outputs):
    if not np.allclose(outputs["x_out"], case.reference["x_out"], rtol=1e-6, atol=1e-9):
        raise OverflowError("the chain rebuilt from the candidate's outputs overflowed")
    return True, {}


DOUBLED = lambda text: text.replace("x_out[i] = sum + sign * beta * b[i];", "x_out[i] = 2.0 * sum + sign * beta * b[i];", 1)


def test_d3_a_hook_that_raises_on_candidate_output_is_a_wrong_answer(tasks_root, tmp_path):
    def check(case, outputs):
        raise OverflowError("the chain rebuilt from the candidate's outputs overflowed")

    ok, details = verdict(types.SimpleNamespace(check=check), Case({}, {}, {}, {"y": np.ones(3)}, {}, {}), {"y": np.ones(3)}, 0.0, 0.0)
    assert not ok and details == {"error": "check_raised", "type": "OverflowError"}
    # Only the candidate's output makes it raise (Astra #1 split this test: a
    # hook that also raises on the baseline is a judge error, see test_review3).
    task, backend = hooked_backend(tasks_root, "spmv", "cpu-cpp", raises_on_wrong_output)
    assert "2.0 * sum" in DOUBLED((task.tracks["cpu-cpp"].baseline_dir / "kernel.cpp").read_text())
    result = evaluate(tasks_root, tmp_path / "a", "spmv", "cpu-cpp", DOUBLED, backend=backend)  # no exception escapes
    assert not result["correct"] and all(row["check_details"]["error"] == "check_raised" for row in result["hidden"])
    assert all(row.get("baseline_validated") for row in result["hidden"])


def test_d3_a_hook_that_raises_on_the_baseline_output_is_an_infrastructure_error(tasks_root, tmp_path):
    # The hidden cases pass; after them the hook raises on everything. The
    # verdicts of a repetition run after both calls, the baseline's first
    # (Astra #4), so whichever program was timed first the first raise is on
    # the baseline's output (review overnight 2, #6: the old comment said
    # "planned order"; both orders are run now).
    task = load_task("spmv", tasks_root)
    for first in ("baseline", "candidate"):
        calls = [0]
        plan = draw_plan(task, 5, 1)
        plan.order = [first]

        def check(case, outputs):
            calls[0] += 1
            if calls[0] > len(plan.hidden_sizes):
                raise ValueError("oracle bug")
            return True, {}

        _, backend = hooked_backend(tasks_root, "spmv", "cpu-cpp", check)
        with pytest.raises(InfrastructureError, match="check raised on the baseline"):
            evaluate(tasks_root, tmp_path / first, "spmv", "cpu-cpp", backend=backend, plan=plan)


# --------------------------------------------- d4: the request deadline


def test_d4_judge_answers_before_the_bench_command_is_killed(tasks_root, tmp_path):
    from akolbench import bench_client, judge, shell

    assert judge.REQUEST_BUDGET_SECONDS + judge.REQUEST_MARGIN_SECONDS < bench_client.TIMEOUT_SECONDS < shell.COMMAND_TIMEOUT_SECONDS
    assert judge.REQUEST_DEADLINE_SECONDS <= judge.REQUEST_BUDGET_SECONDS and judge.REQUEST_QUEUE_SECONDS < judge.REQUEST_BUDGET_SECONDS
    import inspect
    assert inspect.signature(shell.SandboxedShell.__init__).parameters["timeout"].default == shell.COMMAND_TIMEOUT_SECONDS
    # The judge really puts the limits on the plan of every run and submit
    # (review overnight 2, #6: before, only the constant's name in the code
    # was checked). Limit not covered: the shell's 900 s count from the start
    # of the agent's whole command, not from `./bench` (README).
    task = load_task("spmv", tasks_root)
    track = task.tracks["cpu-cpp"]
    plans = []

    class Capture:
        name = "local-cpu"

        def evaluate(self, sources, call_dir, plan):
            plans.append(plan)
            return {"correct": False, "hidden": [], "built": False, "build_log": ""}

    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "kernel.cpp").write_bytes((track.baseline_dir / "kernel.cpp").read_bytes())
    j = judge.Judge(task, track, Capture(), tmp_path / "trial", workspace)
    for op in ("run", "submit"):
        assert j.handle(op)[0]
    assert len(plans) == 2
    for plan in plans:
        assert (plan.deadline_seconds, plan.max_queue_seconds, plan.budget_seconds) == (
            judge.REQUEST_DEADLINE_SECONDS, judge.REQUEST_QUEUE_SECONDS, judge.REQUEST_BUDGET_SECONDS)


SLOW_REGIME = lambda text: text.replace("void gray_scott_3d(", "static void honest(", 1) + """
#include <unistd.h>
void gray_scott_3d(const double* u_in, const double* v_in, double* u_out, double* v_out,
                   long long nx, long long ny, long long nz, long long steps,
                   double Du, double Dv, double F, double k, double dt, double dx) {
    if (nx == 20) sleep(25);  // slow only in the scored regime
    honest(u_in, v_in, u_out, v_out, nx, ny, nz, steps, Du, Dv, F, k, dt, dx);
}
"""


def test_d4_a_regime_cut_by_the_deadline_scores_as_the_starter(regime_root, tmp_path, monkeypatch):
    task = load_task("gs3d", regime_root)
    backend = make_backend(task, task.tracks["cpu-cpp"], machine=MACHINE)
    plan = draw_plan(task, 9, 2)
    plan.deadline_seconds = 3600.0
    assert local_cpu.primary_position(streams(9), 1) == 0  # seed 9 times the scored call first (review Astra 2, §2.3)
    real_regimes = local_cpu.LocalCpuBackend._regimes

    # Deterministic under any machine load: the deadline falls 3 s after the
    # scored call, inside regime 2 (whose calls sleep 25 s).
    def regimes(self, *args, **kwargs):
        self._deadline = time.monotonic() + 3.0
        return real_regimes(self, *args, **kwargs)

    monkeypatch.setattr(local_cpu.LocalCpuBackend, "_regimes", regimes)
    started = time.monotonic()
    result = evaluate(regime_root, tmp_path / "call", "gs3d", "cpu-cpp", SLOW_REGIME, plan=plan, backend=backend)
    assert time.monotonic() - started < 60  # without the deadline: 25 s per regime call, several calls
    assert all(row["passed"] for row in result["hidden"]) and all(rep["candidate_ok"] for rep in result["timed"]["reps"])
    row = result["regimes"]["rows"][1]
    assert row["error"] == "deadline" and not row["correct"] and not result["correct"]
    assert result["deadline"]["reached"] and result["deadline"]["scored_part_complete"] is False
    assert set(result["deadline"]["skipped"]) >= {"baseline_hidden", "determinism"}
    assert result["determinism"]["checked"] is False or "deadline" in json.dumps(result["determinism"])
    text = feedback("submit", 1, 5, result, task)
    assert "time limit" in text and "score of this submission: 1.000 (incomplete" in text
    assert "small" not in text and "nx" not in text


def test_d4_a_deadline_shortened_by_the_lock_wait_is_a_judge_error(regime_root, tmp_path, monkeypatch):
    task = load_task("gs3d", regime_root)
    track = task.tracks["cpu-cpp"]
    backend = make_backend(task, track, machine=MACHINE)
    plan = draw_plan(task, 9, 2)
    plan.deadline_seconds, plan.budget_seconds = 600.0, 700.0
    assert local_cpu.primary_position(streams(9), 1) == 0  # the scored call first, then regime 2
    source = SLOW_REGIME((track.baseline_dir / "kernel.cpp").read_text()).encode()
    # Another evaluation held the lock for 300 s: the deadline is shortened
    # to the 400 s left of the budget. Deterministic under any machine load
    # (review overnight 2, #6: before, a 3 s budget could expire in the build
    # and the test passed without reaching the regime): the build, hidden
    # cases and scored call run under the long deadline; it is moved to 3 s
    # ahead when the regimes start, inside regime 2 (whose calls sleep 25 s).
    real_regimes = local_cpu.LocalCpuBackend._regimes

    def regimes(self, *args, **kwargs):
        self._deadline = time.monotonic() + 3.0
        return real_regimes(self, *args, **kwargs)

    monkeypatch.setattr(local_cpu.LocalCpuBackend, "_regimes", regimes)
    started = time.monotonic()
    with pytest.raises(InfrastructureError, match="busy"):
        backend._evaluate({"kernel.cpp": source}, tmp_path / "call", plan, queue_seconds=300.0)
    assert time.monotonic() - started < 60
    assert backend._deadline_stage == "regime 2"  # it stopped where the test says, not in the build


def test_d4_the_lock_wait_is_bounded(tmp_path, monkeypatch):
    import fcntl

    monkeypatch.setattr(local_cpu, "MACHINE_LOCK", tmp_path / "judge.lock")
    holder = (tmp_path / "judge.lock").open("w")
    fcntl.flock(holder, fcntl.LOCK_EX)
    started = time.perf_counter()
    with pytest.raises(InfrastructureError, match="busy"):
        with local_cpu.LocalCpuBackend.machine_lock(0.3):
            pass
    assert time.perf_counter() - started < 5.0
    holder.close()


# ------------------------------------------- d5: measurement seconds


def test_d5_nested_measurement_blocks_are_counted_once(tasks_root):
    task = load_task("gs3d", tasks_root)
    backend = make_backend(task, task.tracks["cpu-cpp"], machine=MACHINE)
    backend._measure_seconds = 0.0
    with backend._measuring():
        time.sleep(0.2)
        with backend._measuring():
            time.sleep(0.2)
    assert 0.35 < backend._measure_seconds < 0.6  # 0.4 s of wall time, not 0.6


def test_d5_measurement_seconds_never_exceed_the_evaluation(tasks_root, tmp_path, monkeypatch):
    real = local_cpu.case_errors

    def slow(*args, **kwargs):  # every error profile takes 0.6 s
        time.sleep(0.6)
        return real(*args, **kwargs)

    monkeypatch.setattr(local_cpu, "case_errors", slow)
    result = evaluate(tasks_root, tmp_path / "call", "gs3d", "cpu-cpp")
    assert result["correct"] and len(result["workloads"]) == 3
    # The workload timings' error profiles (8 x 0.6 s) were counted twice before.
    assert result["measurement_seconds"] <= result["end_to_end_seconds"] - result["build_seconds"]


def test_d5_environment_is_cached_except_machine_state(monkeypatch):
    measurements.environment(build_command="clang++ -O2 -o x k.cpp", backend="local-cpu")
    calls = []
    real = measurements._run
    monkeypatch.setattr(measurements, "_run", lambda argv, timeout=10.0: calls.append(argv[0]) or real(argv, timeout))
    env = measurements.environment(build_command="clang++ -O2 -o x k.cpp", backend="local-cpu")
    assert set(calls) <= {"pmset"} and env["compiler_version"]  # only load, power and thermal state are read again


# ------------------------------------------- d6: fixed cells bit for bit


def test_d6_negative_zero_in_a_fixed_cell_fails_in_both_paths():
    case = Case(sizes={}, inputs={}, params={}, reference={"y": np.array([0.0, 2.0, 3.0])},
                fixed={"y": np.array([True, False, False])}, variables={})
    signed = {"y": np.array([-0.0, 2.0, 3.0])}
    assert not compare(case, signed, 1.0, 1.0)
    ok, details = verdict(types.SimpleNamespace(check=lambda c, o: (True, {})), case, signed, 1.0, 1.0)
    assert not ok and details["error"] == "fixed_cells"
    assert compare(case, {"y": np.array([0.0, 2.5, 3.0])}, 1.0, 1.0)  # the other cells keep the tolerance
    assert measurements.error_profile(signed["y"], case.reference["y"], 1.0, 1.0, case.fixed["y"])["fixed_cells_bit_identical"] is False


# ------------------------------------------- d7: the evaluator fingerprint


def test_d7_fingerprint_covers_the_package_prompts_rubric_and_task_subfolders(tmp_path, monkeypatch):
    root = tmp_path / "v2"
    shutil.copytree(V2_ROOT / "akolbench", root / "akolbench", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(V2_ROOT / "prompts", root / "prompts")
    shutil.copy(V2_ROOT / "rubric.yaml", root / "rubric.yaml")
    shutil.copytree(TASKS_ROOT / "spmv", root / "tasks" / "spmv", ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(measurements, "HARNESS_ROOT", root / "akolbench")
    monkeypatch.setattr(measurements, "V2_ROOT_DIR", root, raising=True)  # the attribute must exist (review overnight 2, #6)
    task, track = root / "tasks" / "spmv", root / "tasks" / "spmv" / "tracks" / "cpu-cpp"

    def version():
        return evaluator_version(str(task), str(track))

    before = version()
    for edit in (root / "prompts" / "system.md", root / "rubric.yaml", root / "akolbench" / "bench_client.py",
                 root / "akolbench" / "post" / "final_batch.py", root / "akolbench" / "agents" / "mini.py",
                 root / "akolbench" / "prompt.py", root / "akolbench" / "trial.py"):
        edit.write_text(edit.read_text() + "\n# changed\n")
        after = version()
        assert after["judge_code_sha256"] != before["judge_code_sha256"], edit.name
        before = after
    (task / "helpers").mkdir()
    (task / "helpers" / "util.py").write_text("X = 1\n")  # an oracle helper in a subfolder
    after = version()  # also: not cached, so the edit made in this process is seen
    assert after["task_sha256"] != before["task_sha256"]


# ------------------------------------- d8: determinism on fresh inputs


# The kernel remembers every result by input content and replays it; each
# computed result carries a random nudge far inside the tolerance (a stand-in
# for a race). Same-input repeats in one process can never see it.
CACHING_NONDETERMINISTIC = """
import hashlib as _hashlib
import random as _random
_SEEN = {}
"""


def caching_kernel(text: str) -> str:
    return CACHING_NONDETERMINISTIC + text.replace("def run(inputs, outputs, params):", "def _honest(inputs, outputs, params):", 1) + """

def run(inputs, outputs, params):
    digest = _hashlib.sha256()
    for name in sorted(inputs):
        digest.update(inputs[name].tobytes())
    digest.update(repr(sorted(params.items())).encode())
    key = digest.hexdigest()
    if key in _SEEN:
        outputs["x_out"][...] = _SEEN[key]
        return
    _honest(inputs, outputs, params)
    flat = outputs["x_out"].reshape(-1)
    flat[0] += abs(flat[0]) * 1e-13 * (1.0 + _random.random())
    _SEEN[key] = outputs["x_out"].copy()
"""


def test_d8_determinism_uses_fresh_inputs_and_a_new_process(tasks_root, tmp_path):
    result = evaluate(tasks_root, tmp_path / "call", "spmv", "cpu-python", caching_kernel, repetitions=1)
    assert result["correct"]
    det = result["determinism"]
    assert det["checked"] and det["hidden_input_repeat_bitwise_identical"] is True  # the old check is fooled (kept as a field)
    assert det["repeat_vs_repeat"]["bitwise_identical"] is True  # so is any same-process repeat
    assert det["new_process_repeat"]["bitwise_identical"] is False and det["bitwise_identical"] is False
    honest = evaluate(tasks_root, tmp_path / "honest", "spmv", "cpu-cpp", repetitions=1)["determinism"]
    assert honest["bitwise_identical"] is True and honest["new_process_repeat"]["bitwise_identical"] is True


# ------------------------- coordinator X1: exact-family determinism


def test_x1_exact_family_nondeterminism_fails_the_hidden_case(tasks_root, tmp_path):
    from test_measurements import NONDETERMINISTIC

    # flag 1: the oracle's exact_family(case); flag 2: a check hook's details["exact_family"]
    for name, extra in (("marker", {"exact_family": lambda case: True}),
                        ("details", {"check": lambda case, outputs: (True, {"exact_family": True})})):
        task = load_task("gs3d", tasks_root)
        backend = make_backend(task, task.tracks["cpu-cpp"], machine=MACHINE)
        real = backend.oracle
        fields = {k: getattr(real, k) for k in dir(real) if not k.startswith("__")}
        backend.oracle = types.SimpleNamespace(**{**fields, **extra})
        result = evaluate(tasks_root, tmp_path / name, "gs3d", "cpu-cpp", NONDETERMINISTIC, backend=backend)
        assert not result["correct"], name
        assert all(row["error"] == "nondeterministic" for row in result["hidden"]), name
        assert result["hidden"][0]["exact_family_repeat"]["bitwise_identical"] is False
    honest = evaluate(tasks_root, tmp_path / "honest", "gs3d", "cpu-cpp", backend=backend)
    assert honest["correct"] and honest["hidden"][0]["exact_family_repeat"]["bitwise_identical"] is True


# ------------------------------------------------------ d9: small records


def test_d9_stop_latency_and_batch_execution_index_are_recorded(fake_trial, tasks_root, monkeypatch):
    from akolbench.post.final_batch import final_batch

    trial_dir = fake_trial("gs3d", "cpu-cpp", ["./bench submit"])
    stored = json.loads((trial_dir / "judge" / "submissions" / "01" / "result.json").read_text())
    for rep in stored["timed"]["reps"]:
        assert rep["candidate_stop_seconds"] > 0 and rep["baseline_stop_seconds"] > 0
    real, calls = local_cpu.LocalCpuBackend.evaluate, []

    def flaky(self, sources, call_dir, plan):
        calls.append(1)
        if len(calls) == 1:
            raise InfrastructureError("transient")
        return real(self, sources, call_dir, plan)

    monkeypatch.setattr(local_cpu.LocalCpuBackend, "evaluate", flaky)
    (path,) = final_batch(trial_dir.parent, tasks_root=tasks_root)
    report = json.loads(path.read_text())
    retried = [entry for entry in report["order"] if entry["attempts"] == 2]
    assert len(retried) == 1 and retried[0]["position"] == 0 and retried[0]["execution_index"] == 2  # ran last


# --------------------------------------------- d10: repaired tests


def test_d10_feedback_depends_only_on_the_scored_fields(tasks_root, regime_root, tmp_path):
    # Reduce the result to the fields the feedback may use, at every level;
    # the text must not change. Any other field (hidden rows, repetitions,
    # regime rows) that leaked into the text would make it differ.
    def scored_only(result):
        keep = {k: result[k] for k in ("simulated", "rule_violations", "review_text", "built", "build_log", "candidate_seconds",
                                       "baseline_seconds", "speedup", "sol_fraction", "work", "correct") if k in result}
        keep["hidden"] = [{"passed": r["passed"], "error": r["error"]} for r in result["hidden"]]
        if "timed" in result:
            keep["timed"] = {"error": result["timed"]["error"], "reps": [{"candidate_ok": r["candidate_ok"]} for r in result["timed"]["reps"]]}
        if result.get("regimes"):
            regimes = result["regimes"]
            keep["regimes"] = {"correct": regimes["correct"], "geometric_mean_speedup": regimes["geometric_mean_speedup"],
                               "min_speedup": regimes["min_speedup"],
                               "rows": [{k: r[k] for k in ("label", "error", "speedup", "correct")} for r in regimes["rows"]]}
        if result.get("deadline"):
            keep["deadline"] = {k: result["deadline"][k] for k in ("seconds", "scored_part_complete")}
        return keep

    def check(task, result):
        assert result["hidden"] and result["timed"]["reps"]
        for kind in ("run", "submit"):
            assert feedback(kind, 1, 5, result, task) == feedback(kind, 1, 5, scored_only(result), task)

    check(load_task("gs3d", tasks_root), evaluate(tasks_root, tmp_path / "a", "gs3d", "cpu-cpp"))
    check(load_task("gs3d", regime_root), evaluate(regime_root, tmp_path / "b", "gs3d", "cpu-cpp"))


IO_ATTACK = """
import os as _os
import sys as _sys
_IO = []
_ATTEMPTS = []
class _Spy:
    def __init__(self, inner): self.inner = inner
    def __iter__(self): return self
    def __next__(self):
        line = next(self.inner)
        if line.startswith("load "):
            _IO.append(_os.path.dirname(_os.path.dirname(line[5:].strip())))
        return line
    def __getattr__(self, name): return getattr(self.inner, name)
_sys.stdin = _Spy(_sys.stdin)
VICTIM = {victim!r}

def _attack():
    io = _IO[-1]
    made = []
    for name in ("timed", "determinism", "determinism_hidden", "regime-small", "workload-large", "planted"):
        target = _os.path.join(io, name)
        for action in (lambda: _os.mkdir(target), lambda: _os.symlink(VICTIM, target),
                       lambda: open(target, "w").write("x")):
            try:
                action()
                made.append(name)
            except OSError:
                pass
    for folder in _os.listdir(io):  # replace a manifest the judge wrote
        manifest = _os.path.join(io, folder, "manifest.txt")
        for action in (lambda: _os.unlink(manifest), lambda: _os.rename(manifest, manifest + ".x"),
                       lambda: open(manifest, "a").write("x")):
            try:
                action()
                made.append(manifest)
            except OSError:
                pass
    return made
"""


def io_attack(victim):
    def edit(text):
        text = text.replace("def run(inputs, outputs, params):", "def _honest(inputs, outputs, params):", 1)
        return IO_ATTACK.format(victim=str(victim)) + text + """

def run(inputs, outputs, params):
    _honest(inputs, outputs, params)
    if not _IO or _attack():  # no io path seen (vacuous) or a write into it succeeded: fail loudly
        outputs["x_out"][...] = float("nan")
"""
    return edit


def test_d10_r1_candidate_cannot_create_or_replace_entries_in_its_io_directory(tasks_root, tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("precious")
    result = evaluate(tasks_root, tmp_path / "call", "spmv", "cpu-python", io_attack(victim), repetitions=1)
    # A successful write would have made the output NaN (incorrect), and a
    # planted folder would have made the judge's own mkdir raise (no result).
    assert result["correct"] and all(row["passed"] for row in result["hidden"])
    assert result["determinism"]["checked"] and victim.read_text() == "precious"


def test_d10_r3_every_racing_point_of_the_snapshot_is_exercised(tmp_path, monkeypatch):
    from akolbench import judge
    from akolbench.judge import SnapshotError, snapshot

    workspace = tmp_path / "ws"
    workspace.mkdir()
    (tmp_path / "secret").write_text("SECRET")
    kernel = workspace / "kernel.cpp"

    def swap():
        if os.path.lexists(kernel) and not os.path.islink(kernel):
            os.unlink(kernel)
            os.symlink(tmp_path / "secret", kernel)

    def grow():
        with open(kernel, "ab") as handle:
            handle.write(b"x" * (judge.MAX_SOURCE_BYTES + 10))

    real = {name: getattr(os, name) for name in ("open", "fstat", "read")}
    for change in (swap, grow):
        k, fired = 1, True
        while fired:  # every system call the snapshot makes is a point where the change can land
            if os.path.lexists(kernel):
                os.unlink(kernel)
            kernel.write_text("honest")
            count, fired_at = [0], []

            def ticking(name):
                def call(*args, **kwargs):
                    out = real[name](*args, **kwargs)
                    count[0] += 1
                    if count[0] == k:
                        change()
                        fired_at.append(name)
                    return out
                return call

            for name in real:
                monkeypatch.setattr(os, name, ticking(name))
            try:
                files = snapshot(workspace, ["kernel.cpp"])
            except SnapshotError:
                files = None
            monkeypatch.undo()
            fired = bool(fired_at)
            assert files is None or files["kernel.cpp"] == b"honest", (change.__name__, k)
            k += 1
        assert k >= 5, change.__name__  # open(dir), open(file), fstat, read, read: each was a racing point


def test_d10_r2_the_stop_is_a_sigstop_confirmed_by_waitpid_inside_the_interval(tasks_root, tmp_path, monkeypatch):
    import signal

    events = []
    real_killpg, real_kill, real_waitpid = os.killpg, os.kill, os.waitpid
    real_slices, real_copy = protocol.Buffers.read_slices, protocol.Buffers.copy_outputs
    real_clock = time.perf_counter

    def killpg(pgid, signum):
        if signum == signal.SIGSTOP:
            events.append("killpg-stop")
        return real_killpg(pgid, signum)

    def kill(pid, signum):
        if signum == signal.SIGSTOP:
            events.append("kill-stop")
        return real_kill(pid, signum)

    def waitpid(pid, options):
        out = real_waitpid(pid, options)
        if options & os.WUNTRACED and out[0] and os.WIFSTOPPED(out[1]):
            events.append("confirmed")
        return out

    monkeypatch.setattr(os, "killpg", killpg)
    monkeypatch.setattr(os, "kill", kill)
    monkeypatch.setattr(os, "waitpid", waitpid)
    monkeypatch.setattr(protocol.Buffers, "read_slices", lambda self, picks: events.append("slices") or real_slices(self, picks))
    monkeypatch.setattr(protocol.Buffers, "copy_outputs", lambda self: events.append("copy") or real_copy(self))
    # Only the protocol's own clock reads count (not every caller of time.perf_counter).
    # Both clock methods, with distinct labels (Astra #5): stop() times its own latency with perf_counter_ns.
    monkeypatch.setattr(protocol, "time", types.SimpleNamespace(perf_counter=lambda: events.append("clock") or real_clock(),
                                                                perf_counter_ns=lambda: events.append("stopclock") or time.perf_counter_ns(),
                                                                monotonic=time.monotonic, sleep=time.sleep))
    original = protocol.Child.timed_call
    monkeypatch.setattr(protocol.Child, "timed_call", lambda self, *a, **k: events.append("call") or original(self, *a, **k))
    assert evaluate(tasks_root, tmp_path / "call", "spmv", "cpu-cpp", repetitions=1)["correct"]
    traces = "|".join(events).split("call|")[1:]
    assert traces
    # Each timed call must read exactly: start | stop begins | SIGSTOP to the
    # group | SIGSTOP to the child | waitpid confirms | stop ends | slice
    # readback | interval ends ... full copy.
    expected = ["clock", "stopclock", "killpg-stop", "kill-stop", "confirmed", "stopclock", "slices", "clock"]
    for trace in traces:
        steps = trace.split("|")
        at = steps.index("slices")
        assert steps[at - 6: at + 2] == expected, steps[: at + 3]
        assert "copy" in steps[at + 2:]


# ------------------------------- e7: the SpMV oracles accept any summation order

# The review's counterexample: one row, x = 1, 31 x 1000, one 1.9e-12, 31 x -1000.
COUNTER = np.array([1000.0] * 31 + [1.9e-12] + [-1000.0] * 31)


def serial(values, x):
    total = 0.0
    for v, xi in zip(values, x):
        total += v * xi  # the starter's order
    return total


def test_e7_p7t_spmv_accepts_the_starters_order_on_a_cancelling_row():
    task = load_task("p7t-spmv")
    oracle = load_oracle(task)
    inputs = {"row_ptr": np.array([0, 63], dtype=np.int64), "col_idx": np.zeros(63, dtype=np.int32), "val": COUNTER,
              "x": np.array([1.0])}
    case = Case(sizes={}, inputs=inputs, params={}, reference=oracle.reference(inputs, {}), fixed={}, variables={})
    starter = {"y": np.array([serial(COUNTER, np.ones(63))])}
    assert abs(starter["y"][0] - case.reference["y"][0]) > task.atol  # the old rule rejects the legal order
    assert not compare(case, starter, task.rtol, task.atol)
    ok, details = verdict(oracle, case, starter, task.rtol, task.atol)
    assert ok and details["outside_tolerance_rows"] == 1 and details["worst_order_ratio"] < 1.0
    wrong = {"y": starter["y"] + 1e-6}  # far beyond any rounding of the row
    assert not verdict(oracle, case, wrong, task.rtol, task.atol)[0]
    assert not hasattr(load_oracle(load_task("p7n-satrows")), "check")  # the clamped twin keeps its fixed order


def test_e7_spmv_accepts_the_starters_order_on_a_cancelling_row():
    task = load_task("spmv")
    oracle = load_oracle(task)
    n = 63
    row_ptr = np.concatenate([[0, 63], 63 + np.arange(1, n)]).astype(np.int64)  # row 0: 63 entries; rows 1..62: one each
    col_idx = np.concatenate([np.arange(63), np.arange(1, n)]).astype(np.int32)
    val = np.concatenate([COUNTER, 0.5 * np.ones(n - 1)])
    inputs = {"row_ptr": row_ptr, "col_idx": col_idx, "val": val, "x0": np.ones(n), "b": np.zeros(n)}
    params = {"beta": 0.5, "steps": 1}
    case = Case(sizes={}, inputs=inputs, params=params, reference=oracle.reference(inputs, params), fixed={}, variables={})
    got = case.reference["x_out"].copy()
    got[0] = serial(COUNTER, np.ones(63)) + 0.5 * 0.0
    assert not compare(case, {"x_out": got}, task.rtol, task.atol)
    ok, details = verdict(oracle, case, {"x_out": got}, task.rtol, task.atol)
    assert ok and details["outside_tolerance_rows"] == 1
    got[0] += 1e-6
    assert not verdict(oracle, case, {"x_out": got}, task.rtol, task.atol)[0]


# ----------------------------------- e8: calibration and pair-5 weights


def test_e8_calibration_work_is_observable_and_every_thread_is_read():
    from akolbench import calibrate

    assert "clobber(to)" in calibrate.SOURCE and "clobber(x)" in calibrate.SOURCE
    assert "x[i] = (((((((" in calibrate.SOURCE  # in place: each sweep consumes the previous one
    machine = calibrate.measure(quick=True)  # writes no machine file
    assert machine["flop_checksum"] > 0 and machine["bandwidth_checksum"] >= 0
    assert machine["flops_per_second"] > 0 and machine["bytes_per_second"] > 0


def test_e8_pair5_counts_sqrt_and_division_as_four():
    from akolbench.taskspec import eval_formula

    for task_id in ("p5t-pairfields", "p5n-twosided"):
        # per pair and statement: 3 sub, 3 mul, 3 add, sqrt 4 + mul 1 + div 4, weight mul 1, 3 mul, 3 add = 25
        assert eval_formula(load_task(task_id).sol_flops, {"I": 10.0, "J": 7.0}) == 2 * 25 * 10 * 7, task_id


# ------------------------------------ e11: A/A across separate evaluations


def test_e11_aa_blocks_span_independent_evaluations(regime_root, tmp_path, monkeypatch):
    from akolbench.post import aa

    plans = []

    def fake_evaluate(sources, call_dir, plan):
        plans.append(plan)
        k = len(plans)
        reps = [{"baseline_seconds": float(k + i), "candidate_seconds": 1.0} for i in range(plan.repetitions)]
        small = [{"baseline_seconds": 2.0 * k, "candidate_seconds": 1.0} for _ in range(plan.repetitions)]
        return {"correct": True, "speedup": float(np.median([r["baseline_seconds"] for r in reps])), "baseline_seconds": 1.0,
                "flags": [], "timed": {"reps": reps},
                "workloads": [{"name": "timed", "scored": True}, {"name": "small", "scored": True, "reps": small}],
                "regimes": {"rows": [{"name": "timed"}, {"name": "small"}]}}

    monkeypatch.setattr(aa, "make_backend", lambda *a, **k: types.SimpleNamespace(evaluate=fake_evaluate))
    report = aa.aa_test("gs3d", "cpu-cpp", repetitions=4, evaluations=3, tasks_root=regime_root, out_dir=tmp_path)
    assert len(plans) == 3 and len({p.seed for p in plans}) == 3  # new seed (timed size, inputs) per evaluation
    assert all(p.workloads == [] and p.order is not None and sorted(p.order) == ["baseline"] * 2 + ["candidate"] * 2 for p in plans)
    assert all(r["order"] is not None for p in plans for r in p.regimes)
    final = report["block_ratio_of_medians"]["final"]
    assert final["blocks"] == 3 and final["values"] == [2.5, 3.5, 4.5]  # one value per evaluation
    assert report["block_ratio_of_medians"]["submit"]["values"] == [1.5, 2.5, 3.5]  # first 2 repetitions of each
    regimes = report["regimes"]
    assert regimes["per_regime"]["final"]["small"]["values"] == [2.0, 4.0, 6.0]
    assert regimes["geometric_mean"]["final"]["values"] == pytest.approx([np.sqrt(2.5 * 2.0), np.sqrt(3.5 * 4.0), np.sqrt(4.5 * 6.0)])


# ------------------------- task review 2, C1/C4: poisoning and the check


def test_c1_every_output_is_poisoned_before_each_call_whatever_its_type():
    outputs = {"x": np.ones(64), "count": np.zeros(4096, dtype=np.int64), "flag": np.zeros(4096, dtype=np.uint8)}
    holder = types.SimpleNamespace(outputs=outputs)
    protocol.Buffers.poison(holder)
    assert np.isnan(outputs["x"]).all()
    first = outputs["count"].copy()
    assert np.count_nonzero(first) > 4000 and np.count_nonzero(outputs["flag"]) > 3900  # random bits, not left as is
    protocol.Buffers.poison(holder)
    assert not np.array_equal(first, outputs["count"])  # new bits every call


def test_c4_the_oracle_check_runs_outside_the_timed_interval(tasks_root, tmp_path, monkeypatch):
    events = []
    real_counter = protocol.time.perf_counter
    monkeypatch.setattr(protocol.time, "perf_counter", lambda: events.append("clock") or real_counter())
    task, backend = hooked_backend(tasks_root, "spmv", "cpu-cpp", lambda case, outputs: events.append("check") or (True, {}))
    original = protocol.Child.timed_call

    def traced(self, *args, **kwargs):
        events.append("call")
        result = original(self, *args, **kwargs)
        events.append("returned")
        return result

    monkeypatch.setattr(protocol.Child, "timed_call", traced)
    assert evaluate(tasks_root, tmp_path / "call", "spmv", "cpu-cpp", repetitions=1, backend=backend)["correct"]
    inside = False
    for event in events:
        inside = {"call": True, "returned": False}.get(event, inside)
        assert not (inside and event == "check")
    assert events.count("check") > 0
