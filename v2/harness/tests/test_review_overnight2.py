"""Regression tests for the overnight harness review 2
(reviews/review_overnight_harness_2.md, section 2, defects 1-9, and the
earlier cut-off attempt a cut-off review attempt (not kept)).

Each test names the item it reproduces (o1 = defect 1, ...; hook = the
return contract, wall = the wall-time exclusion). Each failed against the
tree as reviewed (a copy taken before these fixes) unless its comment says
otherwise. No test reads ~/ant.env or calls a model.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import signal
import types
from pathlib import Path

import numpy as np
import pytest

from akolbench import judge as judge_module
from akolbench.agents import Budgets
from akolbench.backends import InfrastructureError, draw_plan, make_backend
from akolbench.backends import local_cpu
from akolbench.judge import Judge
from akolbench.oracle_api import Case, verdict
from akolbench.post.final_batch import select, trial_row
from akolbench.taskspec import load_task
from akolbench.trial import _excluded_seconds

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


def with_oracle(backend, **replace):
    real = backend.oracle
    fields = {k: getattr(real, k) for k in dir(real) if not k.startswith("__")}
    backend.oracle = types.SimpleNamespace(**{**fields, **replace})
    return backend


def judge_for(tasks_root, tmp_path, task_id, track_name, backend=None):
    task = load_task(task_id, tasks_root)
    track = task.tracks[track_name]
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / track.editable[0]).write_bytes((track.baseline_dir / track.editable[0]).read_bytes())
    backend = backend or make_backend(task, track, machine=MACHINE)
    return Judge(task, track, backend, tmp_path / "trial", workspace), tmp_path / "trial"


# ----------------------------- o1: measurement-only work never makes a judge error


def test_o1_a_raising_code_features_step_still_scores_the_submission(tasks_root, tmp_path, monkeypatch):
    def broken(sources, starter):
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "a byte in a comment")

    monkeypatch.setattr(judge_module, "code_features", broken)
    judge, trial_dir = judge_for(tasks_root, tmp_path, "spmv", "cpu-cpp")
    ok, text = judge.handle("submit")
    assert ok and "JUDGE ERROR" not in text and "score of this submission" in text
    assert judge.submissions and judge.submissions[0]["correct"] and not judge.judge_errors
    stored = json.loads((trial_dir / "judge" / "submissions" / "01" / "result.json").read_text())
    assert stored["post_evaluation_errors"]["code_features"] == "UnicodeDecodeError"
    assert stored["code_features"] == {"error": "UnicodeDecodeError"}


def test_o1_a_post_evaluation_step_that_hangs_is_cut_short(monkeypatch):
    import time

    failures: dict = {}
    started = time.monotonic()
    out = judge_module._guarded(failures, "slow", lambda: time.sleep(5), seconds=0.3)
    assert time.monotonic() - started < 2.0
    assert out == {"error": "timeout after 0 s"} and "timeout" in failures["slow"]


def test_o1_measurement_steps_that_raise_are_recorded_not_raised(tasks_root, tmp_path, monkeypatch):
    def determinism(self, *args, **kwargs):
        raise BlockingIOError(35, "Resource temporarily unavailable")  # EAGAIN while spawning

    monkeypatch.setattr(local_cpu.LocalCpuBackend, "_determinism", determinism)
    monkeypatch.setattr(local_cpu, "case_errors", lambda *a, **k: (_ for _ in ()).throw(ValueError("profile")))
    result = evaluate(tasks_root, tmp_path / "a", "gs3d", "cpu-cpp")
    assert result["correct"] and result["speedup"] > 0
    assert result["measurement_errors"] == {"determinism": "BlockingIOError"}
    assert result["determinism"]["checked"] is False and result["determinism"]["error"] == "BlockingIOError"
    assert result["hidden"][0]["errors"] == {"error": "ValueError"}
    assert result["timed"]["reps"][0]["candidate_errors"] == {"error": "ValueError"}

    def workloads(self, *args, **kwargs):
        raise RuntimeError("a broken helper")

    monkeypatch.setattr(local_cpu.LocalCpuBackend, "_workloads", workloads)
    result = evaluate(tasks_root, tmp_path / "b", "gs3d", "cpu-cpp")
    assert result["correct"] and result["measurement_errors"]["workloads"] == "RuntimeError"


# ----------------------------- o2: the batch uses the session's evaluator


def test_o2_a_session_judged_by_another_evaluator_is_an_infrastructure_error():
    snapshot = {"judge_code_sha256": "a", "task_sha256": "t", "track_sha256": "k", "authoring_sha256": "x"}
    result = {"correct": True, "speedup": 2.0, "candidate_seconds": 1.0, "baseline_seconds": 2.0}
    trial = {"trial_id": "t", "task": "gs3d", "track": "cpu-cpp", "termination": "step_limit",
             "submissions": [{"number": 1, "correct": True, "score": 2.0, "speedup": 2.0}],
             # a verified session identity (review Astra 2, #1: without one the trial is not eligible)
             "evaluator": snapshot, "evaluator_source": "judge snapshot",
             "batch_evaluator": snapshot, "session_evaluators": {1: snapshot | {"task_sha256": "OLD"}}}
    row = trial_row(trial, {1: result}, {"correct": True, "baseline_seconds": 2.0}, True)
    assert row["status"] == "infrastructure_error" and row["session_evaluator_mismatch"] == [1]
    # an authoring-only difference decides no verdict: not a mismatch
    same = trial | {"session_evaluators": {1: snapshot | {"authoring_sha256": "other"}}}
    assert trial_row(same, {1: result}, {"correct": True, "baseline_seconds": 2.0}, True)["status"] == "ok"


def test_o2_final_batch_compares_each_session_result_with_its_snapshot(fake_trial, tasks_root):
    from akolbench.post.final_batch import final_batch

    trial_dir = fake_trial("gs3d", "cpu-cpp", ["./bench submit"])
    state = json.loads((trial_dir / "judge" / "state.json").read_text())
    record = json.loads((trial_dir / "trial.json").read_text())
    assert state["evaluator"] and record["evaluator"] == state["evaluator"]  # trial.json: the judge's snapshot
    assert record["evaluator_source"] == "judge snapshot"
    stored_path = trial_dir / "judge" / "submissions" / "01" / "result.json"
    stored = json.loads(stored_path.read_text())
    stored["evaluator"] = stored["evaluator"] | {"task_sha256": "an older oracle"}
    stored_path.write_text(json.dumps(stored))
    (path,) = final_batch(trial_dir.parent, tasks_root=tasks_root, repetitions=2)
    row = json.loads(path.read_text())["trials"][0]
    assert row["status"] == "infrastructure_error" and row["session_evaluator_mismatch"] == [1]


# ----------------------------- o3: the exact-family repeat cannot be replayed

# The kernel remembers its output by input content and replays it; each
# computed output carries a random nudge (a stand-in for a race).
CACHING = """
import hashlib as _hashlib
import random as _random
_SEEN = {}
"""


def caching_kernel(text: str) -> str:
    return CACHING + text.replace("def run(inputs, outputs, params):", "def _honest(inputs, outputs, params):", 1) + """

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


def test_o3_a_replaying_racy_kernel_fails_the_exact_family(tasks_root, tmp_path):
    task = load_task("spmv", tasks_root)
    backend = with_oracle(make_backend(task, task.tracks["cpu-python"], machine=MACHINE), exact_family=lambda case: True)
    result = evaluate(tasks_root, tmp_path / "call", "spmv", "cpu-python", caching_kernel, repetitions=1, backend=backend)
    assert not result["correct"] and result["hidden"][0]["error"] == "nondeterministic"
    repeat = result["hidden"][0]["exact_family_repeat"]
    assert repeat["same_process"]["bitwise_identical"] is True  # the replay fools a same-process repeat
    assert repeat["new_process"]["bitwise_identical"] is False and repeat["bitwise_identical"] is False
    honest = evaluate(tasks_root, tmp_path / "honest", "spmv", "cpu-python", repetitions=1, backend=backend)
    assert honest["correct"] and honest["hidden"][0]["exact_family_repeat"]["new_process"]["bitwise_identical"] is True


# ----------------------------- hook: the check hook's return contract


@pytest.mark.parametrize("returned", [[False, {}], {"ok": False}, (0, {}), (False, {}, 1), "no", None])
def test_hook_a_return_outside_the_contract_is_an_infrastructure_error(returned):
    case = Case({}, {}, {}, {"y": np.ones(3)}, {}, {})
    with pytest.raises(InfrastructureError, match="contract"):
        verdict(types.SimpleNamespace(check=lambda c, o: returned), case, {"y": np.ones(3)}, 0.0, 0.0)


def test_hook_bools_and_numpy_bools_are_accepted():
    case = Case({}, {}, {}, {"y": np.ones(3)}, {}, {})
    for returned, expected in ((True, True), (np.bool_(False), False), ((np.bool_(True), None), True),
                               ((False, {"why": 1}), False)):
        ok, details = verdict(types.SimpleNamespace(check=lambda c, o: returned), case, {"y": np.ones(3)}, 0.0, 0.0)
        assert ok is expected and isinstance(details, dict)


def test_hook_a_list_return_through_an_evaluation_is_a_judge_error(tasks_root, tmp_path):
    task = load_task("spmv", tasks_root)
    backend = with_oracle(make_backend(task, task.tracks["cpu-cpp"], machine=MACHINE), check=lambda case, outputs: [False, {}])
    with pytest.raises(InfrastructureError, match="contract"):
        evaluate(tasks_root, tmp_path / "call", "spmv", "cpu-cpp", backend=backend)


def test_hook_termcheck_negative_control_rejects_an_accept_all_hook(tasks_root):
    from akolbench.oracle_api import load_oracle, make_case
    from akolbench.post.termcheck import hook_control

    task = load_task("spmv", tasks_root)
    real = load_oracle(task)
    rng = np.random.default_rng(0)
    cases = [make_case(real, rng, {"nrows": 60, "row_nnz": 3, "steps": 2}) for _ in range(2)]
    assert hook_control(task, real, cases)["ok"] is True  # the real hook rejects the wrong output
    lax = types.SimpleNamespace(**{k: getattr(real, k) for k in dir(real) if not k.startswith("__")}, )
    lax.check = lambda case, outputs: (True, {})
    report = hook_control(task, lax, cases)
    assert report["ok"] is False and report["rejected"] == 0


# ----------------------------- wall: candidate time inside measurement blocks

SLOW_AT_WORKLOAD = lambda text: text.replace("void gray_scott_3d(", "static void honest(", 1) + """
#include <unistd.h>
void gray_scott_3d(const double* u_in, const double* v_in, double* u_out, double* v_out,
                   long long nx, long long ny, long long nz, long long steps,
                   double Du, double Dv, double F, double k, double dt, double dx) {
    if (nx == 20) usleep(800000);  // slow only at the unscored `small` workload size
    honest(u_in, v_in, u_out, v_out, nx, ny, nz, steps, Du, Dv, F, k, dt, dx);
}
"""


def test_wall_candidate_seconds_inside_measurement_count_toward_active_time(tasks_root, tmp_path):
    result = evaluate(tasks_root, tmp_path / "call", "gs3d", "cpu-cpp", SLOW_AT_WORKLOAD)
    assert result["correct"]
    # warmup + 2 repetitions at nx = 20, 0.8 s each
    assert result["measurement_candidate_seconds"] >= 2.0
    assert result["measurement_candidate_seconds"] <= result["measurement_seconds"]
    events = tmp_path / "trial" / "judge"
    events.mkdir(parents=True)
    (events / "events.jsonl").write_text(json.dumps({"event": "submit", "measurement_seconds": 10.0,
                                                     "measurement_excluded_seconds": 3.0}) + "\n")
    assert _excluded_seconds(tmp_path / "trial") == pytest.approx(3.0)  # only the judge's share is left out


def test_wall_the_judge_logs_the_excluded_share(tasks_root, tmp_path):
    judge, trial_dir = judge_for(tasks_root, tmp_path, "spmv", "cpu-cpp")
    assert judge.handle("submit")[0]
    entry = judge.submissions[0]
    assert entry["measurement_excluded_seconds"] <= entry["measurement_seconds"] + 5.0
    assert entry["measurement_candidate_seconds"] > 0  # the determinism calls and workloads ran candidate code
    row = [json.loads(line) for line in (trial_dir / "judge" / "events.jsonl").read_text().splitlines()][-1]
    assert row["measurement_excluded_seconds"] == pytest.approx(entry["measurement_excluded_seconds"])


# ----------------------------- o5: compaction against a provider with both rules


def _plain(message):
    return {k: message.get(k) for k in ("role", "content", "tool_calls", "tool_call_id")}


def _bind(prefix):
    return hashlib.sha256(json.dumps([_plain(m) for m in prefix], sort_keys=True, default=str).encode()).hexdigest()


class ThinkingProvider:
    """A scripted model that enforces the provider's two thinking rules:
    1. a thinking block is valid only if the messages before it are exactly
       those it was made after (its signature binds that prefix);
    2. when the request continues a tool loop (last message a tool result),
       the final assistant message must carry its thinking."""

    def __init__(self, turns):
        self.turns, self.calls, self.config = turns, 0, types.SimpleNamespace(model_name="scripted-thinker")

    def get_template_vars(self, **kwargs):
        return {}

    def format_message(self, **kwargs):
        return dict(kwargs)

    def serialize(self):
        return {}

    def query(self, messages, **kwargs):
        for index, message in enumerate(messages):
            for block in message.get("thinking_blocks") or []:
                if block["signature"] != _bind(messages[:index]):
                    raise RuntimeError("400 Invalid `signature` in `thinking` block: bound to a different conversation")
        if messages[-1].get("role") == "tool":
            last = next(m for m in reversed(messages) if m.get("role") == "assistant")
            if not last.get("thinking_blocks"):
                raise RuntimeError("400 a final `assistant` message must start with a thinking block")
        command = self.turns[min(self.calls, len(self.turns) - 1)]
        self.calls += 1
        usage = {"input": 100, "output": 10, "cache_read": 0, "cache_write": 0}
        return {"role": "assistant", "content": "working", "tool_calls": [{"id": f"c{self.calls}", "command": command}],
                "thinking_blocks": [{"type": "thinking", "thinking": "hmm", "signature": _bind(messages)}],
                "extra": {"actions": [{"command": command, "tool_call_id": f"c{self.calls}"}], "cost": 0.0, "usage": usage}}

    def format_observation_messages(self, message, outputs, template_vars=None):
        call = message["extra"]["actions"][0]["tool_call_id"]
        return [{"role": "tool", "tool_call_id": call, "content": json.dumps(outputs[0] if outputs else {})}]


class _Env:
    def execute(self, action, cwd="", *, timeout=None):
        return {"output": "ok", "returncode": 0, "exception_info": ""}

    def get_template_vars(self, **kwargs):
        return {}

    def serialize(self):
        return {}


def test_o5_compaction_satisfies_both_thinking_rules(monkeypatch):
    import litellm

    from akolbench.agents.mini import TrialAgent

    def completion(**kwargs):
        message = types.SimpleNamespace(content="SUMMARY.")
        usage = types.SimpleNamespace(prompt_tokens=50, completion_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)], usage=usage, model="scripted")

    monkeypatch.setattr(litellm, "completion", completion)
    provider = ThinkingProvider([f"echo {i}" for i in range(12)])
    agent = TrialAgent(provider, _Env(), budgets=Budgets(steps=10, max_usd=5.0, wall_seconds=600, compact_at_tokens=10),
                       on_step=lambda n: None, excluded_seconds=lambda: 0.0, system_template="system",
                       instance_template="{{ task }}")
    exit_info = agent.run(task="t")
    assert exit_info["exit_status"] == "StepLimit" and agent.n_calls == 10  # no provider rejection ended it
    assert agent.compactions and all(event.get("kept_turns_as_text") for event in agent.compactions)
    assert any("$ echo" in str(m.get("content")) for m in agent.messages)  # the recent commands are still in context


# ----------------------------- o8: batch ties are broken like the session


def test_o8_batch_selection_breaks_score_ties_by_the_raw_speedup():
    submissions = [{"number": 1, "correct": True, "score": 1.0, "speedup": 0.80},
                   {"number": 2, "correct": True, "score": 1.0, "speedup": 0.95}]
    batch = {n: {"correct": True, "speedup": 1.1, "candidate_seconds": 1.0, "baseline_seconds": 1.1} for n in (1, 2)}
    assert select(submissions, batch)["selected_submission"] == 2
    regimes = [{"number": 1, "correct": True, "score": 1.0, "speedup": 3.0, "regime_speedups": [3.0, 0.1],
                "regime_geometric_mean_speedup": 0.55},
               {"number": 2, "correct": True, "score": 1.0, "speedup": 0.9, "regime_speedups": [0.9, 0.9],
                "regime_geometric_mean_speedup": 0.9}]
    assert select(regimes, batch)["selected_submission"] == 2


# ----------------------------- o9: the lock-timeout race


def test_o9_an_alarm_just_after_flock_returns_keeps_the_lock(tmp_path, monkeypatch):
    real_flock = fcntl.flock
    fired = [False]

    def flock(handle, operation):
        real_flock(handle, operation)
        if not fired[0] and operation == fcntl.LOCK_EX:
            fired[0] = True
            signal.raise_signal(signal.SIGALRM)  # the timer fires after the lock was taken

    monkeypatch.setattr(fcntl, "flock", flock)
    with (tmp_path / "judge.lock").open("a") as handle:
        assert local_cpu._flock_within(handle, 30.0) is True
        assert fired[0]
