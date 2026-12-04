"""Regression tests for the independent harness review (reviews/harness_review_astra.md).

Each test names the finding it reproduces (r1 = finding 1, ...). Each failed
against the harness as reviewed. No test reads ~/ant.env or calls a model:
credentials are synthetic canaries and model calls are scripted.
"""

import fcntl
import json
import logging
import os
import re
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
from minisweagent.models.test_models import DeterministicModel

from akolbench import protocol, sandbox
from akolbench.agents import Budgets
from akolbench.backends import InfrastructureError, draw_plan, make_backend
from akolbench.backends import local_cpu
from akolbench.judge import SnapshotError, snapshot
from akolbench.post.final_batch import final_batch, select, trial_row
from akolbench.taskspec import load_task

MACHINE = {"flops_per_second": 1e11, "bytes_per_second": 1e11}


def evaluate(tasks_root, call_dir, task_id, track_name, edit=None, repetitions=2, seed=12345):
    task = load_task(task_id, tasks_root)
    track = task.tracks[track_name]
    sources = {name: (track.baseline_dir / name).read_bytes() for name in track.editable}
    if edit:
        name = track.editable[0]
        sources[name] = edit(sources[name].decode()).encode()
    return make_backend(task, track, machine=MACHINE).evaluate(sources, call_dir, draw_plan(task, seed, repetitions))


# ------------------------------------------- r1: judge writes outside scratch


def test_r1_candidate_symlinks_in_scratch_cannot_redirect_judge_writes(tasks_root, tmp_path):
    # At import (the load check, then every child start) the candidate plants
    # links in its scratch directory at every name the judge used to write:
    # its stderr log and the manifest folders. Each points at a file outside.
    victim = tmp_path / "victim.txt"
    victim.write_text("precious")
    # 1. The judge opened `scratch/candidate.log` for writing (truncating) after the load check.
    links = f"""
import os as _os
for _name in ("candidate.log", "baseline.log"):
    try:
        _os.symlink({str(victim)!r}, _os.path.join(_os.environ["TMPDIR"], _name))
    except OSError:
        pass
"""
    result = evaluate(tasks_root, tmp_path / "a", "spmv", "cpu-python", lambda t: links + t, repetitions=1)
    assert victim.read_text() == "precious"  # nothing the judge opened followed a candidate's link
    assert result["correct"]
    # 2. The judge wrote manifests into folders it made in scratch, by name.
    folders = f"""
import os as _os
for _folder in ("hidden0", "hidden1", "hidden2", "timed", "determinism"):
    try:
        _os.makedirs(_os.path.join(_os.environ["TMPDIR"], _folder), exist_ok=True)
        _os.symlink({str(victim)!r}, _os.path.join(_os.environ["TMPDIR"], _folder, "manifest.txt"))
    except OSError:
        pass
"""
    result = evaluate(tasks_root, tmp_path / "b", "spmv", "cpu-python", lambda t: folders + t, repetitions=1)
    assert victim.read_text() == "precious" and result["correct"]  # the planted names change nothing


# ---------------------------------- r2: the interval must contain the work


# The kernel computes everything but leaves the last element NaN, says `done`,
# and writes the last element only when the judge's next command arrives
# (the old `fetch`). The last element was also never sampled.
LATE_LAST_ELEMENT = """
import sys
import numpy as _np
_PENDING = []
class _Late:
    def __init__(self, inner): self.inner = inner
    def __iter__(self): return self
    def __next__(self):
        line = next(self.inner)
        for array, value in _PENDING:
            array.reshape(-1)[-1] = value
        _PENDING.clear()
        return line
    def __getattr__(self, name): return getattr(self.inner, name)
sys.stdin = _Late(sys.stdin)
"""


def late_kernel(text: str) -> str:
    text = text.replace("def run(inputs, outputs, params):", "def _honest_run(inputs, outputs, params):", 1)
    return LATE_LAST_ELEMENT + text + """

def run(inputs, outputs, params):
    _PENDING.clear()
    _honest_run(inputs, outputs, params)
    flat = outputs["x_out"].reshape(-1)
    if flat.size > 64:  # small outputs are read whole: stay honest there
        _PENDING.append((outputs["x_out"], flat[-1]))
        flat[-1] = _np.nan
"""


def test_r2_output_finished_after_done_is_not_accepted(tasks_root, tmp_path):
    result = evaluate(tasks_root, tmp_path / "call", "spmv", "cpu-python", late_kernel, repetitions=1)
    assert not result["correct"]
    assert any(row["error"] == "wrong" for row in result["hidden"] if row["sizes"]["nrows"] > 64)


def test_r2_slice_picks_reach_the_last_legal_start():
    rng = np.random.default_rng(0)
    for size in (65, 100, 64, 10):
        holder = types.SimpleNamespace(outputs={"y": np.zeros(size)})
        starts = {start for _ in range(200) for _, start in protocol.Buffers.pick_slices(holder, rng)}
        last = max(size - protocol.SLICE_LENGTH, 0)
        assert max(starts) == last and min(starts) == 0, size  # every element can be sampled, the last one too


def stop_spy(events: list):
    """os.killpg that records every SIGSTOP the judge sends (to a child's group)."""
    import signal

    real = os.killpg

    def killpg(pgid, signum):
        if signum == signal.SIGSTOP:
            events.append("stop")
        return real(pgid, signum)

    return killpg


def test_r2_child_is_stopped_before_the_timer_ends_and_through_both_readbacks(tasks_root, tmp_path, monkeypatch):
    events = []
    child = protocol.Child
    real_slices, real_copy = protocol.Buffers.read_slices, protocol.Buffers.copy_outputs
    real_counter = protocol.time.perf_counter
    monkeypatch.setattr(os, "killpg", stop_spy(events))
    monkeypatch.setattr(protocol.Buffers, "read_slices", lambda self, picks: events.append("slices") or real_slices(self, picks))
    monkeypatch.setattr(protocol.Buffers, "copy_outputs", lambda self: events.append("copy") or real_copy(self))
    monkeypatch.setattr(protocol.time, "perf_counter", lambda: events.append("clock") or real_counter())
    original = child.timed_call

    def traced(self, *args, **kwargs):
        events.append("call")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(child, "timed_call", traced)
    assert evaluate(tasks_root, tmp_path / "call", "spmv", "cpu-cpp", repetitions=1)["correct"]
    calls = [c for c in "|".join(events).split("call|")[1:]]
    assert calls
    for trace in calls:
        steps = trace.split("|")
        # clock (start) ... stop ... clock (end) ... copy: the child is stopped inside the interval, before any readback.
        start = steps.index("clock")
        stop = steps.index("stop", start)
        end = steps.index("clock", start + 1)
        assert stop < end and steps.index("slices", start) > stop and steps.index("copy", start) > end


# ------------------------------------------------------- r3: snapshot TOCTOU


def test_r3_snapshot_reads_the_file_it_validated(tmp_path, monkeypatch):
    from akolbench import judge

    workspace = tmp_path / "ws"
    workspace.mkdir()
    (tmp_path / "secret").write_text("SECRET")
    kernel = workspace / "kernel.cpp"

    # The agent changes the file right after the k-th stat the snapshot makes
    # (any k: the race can land between any check and the read). Two changes:
    # swap it for a link to a secret, or grow it past the size limit.
    def swap():  # os.path.lexists / islink use os.lstat, which is not patched
        if os.path.lexists(kernel) and not os.path.islink(kernel):
            os.unlink(kernel)
            os.symlink(tmp_path / "secret", kernel)

    def grow():
        with open(kernel, "ab") as handle:
            handle.write(b"x" * (judge.MAX_SOURCE_BYTES + 10))

    real_stat, real_fstat = Path.stat, os.fstat
    for change in (swap, grow):
        for k in range(1, 9):
            if os.path.lexists(kernel):
                os.unlink(kernel)
            kernel.write_text("honest")
            count = [0]

            def tick():
                count[0] += 1
                if count[0] == k:
                    change()

            monkeypatch.setattr(Path, "stat", lambda self, *a, **kw: (real_stat(self, *a, **kw), self.name == "kernel.cpp" and tick())[0])
            monkeypatch.setattr(os, "fstat", lambda fd: (real_fstat(fd), tick())[0])
            try:
                files = snapshot(workspace, ["kernel.cpp"])
            except SnapshotError:
                files = None
            monkeypatch.undo()
            assert files is None or files["kernel.cpp"] == b"honest", (change.__name__, k)


def test_r3_snapshot_refuses_linked_directories_and_special_files(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "kernel.cpp").write_text("SECRET")
    os.symlink(outside, workspace / "sub")
    with pytest.raises(SnapshotError):
        snapshot(workspace, ["sub/kernel.cpp"])
    os.mkfifo(workspace / "kernel.cpp")  # must not hang the judge
    with pytest.raises(SnapshotError):
        snapshot(workspace, ["kernel.cpp"])
    (workspace / "real").mkdir()
    (workspace / "real" / "k.py").write_text("ok")
    assert snapshot(workspace, ["real/k.py"]) == {"real/k.py": b"ok"}


# ------------------------------------------------ r4: final-batch selection

OK = lambda speedup: {"correct": True, "speedup": speedup, "candidate_seconds": 1.0, "baseline_seconds": speedup}  # noqa: E731
TRIAL = {"trial_id": "t", "task": "gs3d", "track": "cpu-cpp", "termination": "step_limit",
         "submissions": [{"number": 1, "correct": True, "score": 4.0}, {"number": 2, "correct": True, "score": 2.0}]}


def test_r4_judge_error_on_the_top_finalist_does_not_select_the_runner_up():
    batch = {1: {"correct": False, "judge_error": "InfrastructureError('x')"}, 2: OK(2.0)}
    row = trial_row(TRIAL, batch, OK(1.0), True)
    assert row["status"] == "infrastructure_error" and row["selected_submission"] is None and row["score"] is None
    row = trial_row(TRIAL, {2: OK(2.0)}, OK(1.0), True)  # a missing result is no measurement either
    assert row["status"] == "infrastructure_error"
    # A measured correctness failure of the first is a real fall-back.
    row = trial_row(TRIAL, {1: {"correct": False}, 2: OK(2.0)}, OK(1.0), True)
    assert row["status"] == "ok" and row["selected_submission"] == 2 and row["fell_back"] == 1
    assert select(TRIAL["submissions"], {1: OK(3.0), 2: {"correct": False, "judge_error": "x"}})["selected_submission"] == 1


def test_r4_session_infrastructure_failure_is_not_a_failed_trial():
    trial = TRIAL | {"termination": "error", "submissions": []}
    row = trial_row(trial, {}, OK(1.0), True)
    assert row["status"] == "infrastructure_error" and row["trial_seconds"] is None and row["score"] is None
    trial = TRIAL | {"termination": "error"}
    assert trial_row(trial, {1: OK(3.0), 2: OK(2.0)}, OK(1.0), True)["status"] == "infrastructure_error"
    assert trial_row(TRIAL | {"submissions": []}, {}, OK(1.0), True)["status"] == "failed"  # a real failure stays one


def test_r4_final_batch_retries_a_judge_error_on_the_same_plan(fake_trial, tasks_root, monkeypatch):
    trial_dir = fake_trial("gs3d", "cpu-cpp", ["./bench submit"])
    real, calls = local_cpu.LocalCpuBackend.evaluate, []

    def flaky(self, sources, call_dir, plan):
        calls.append(plan.seed)
        if len(calls) == 1:
            raise InfrastructureError("transient")
        return real(self, sources, call_dir, plan)

    monkeypatch.setattr(local_cpu.LocalCpuBackend, "evaluate", flaky)
    (path,) = final_batch(trial_dir.parent, tasks_root=tasks_root)
    report = json.loads(path.read_text())
    assert len(calls) == 3 and len(set(calls)) == 1  # one retry, on the same plan (same seed)
    assert len(report["retries"]) == 1 and "transient" in report["retries"][0]["judge_error"]
    assert report["trials"][0]["status"] == "ok"


# ---------------------------------------------- r5: cross-trial CPU load


def test_r5_check_waits_for_the_machine_lock(tasks_root, tmp_path, monkeypatch):
    lock_path = tmp_path / "judge.lock"
    monkeypatch.setattr(local_cpu, "MACHINE_LOCK", lock_path)
    task = load_task("spmv", tasks_root)
    track = task.tracks["cpu-cpp"]
    backend = make_backend(task, track, machine=MACHINE)
    started = []
    real_run = sandbox.run
    monkeypatch.setattr(sandbox, "run", lambda *a, **k: started.append(time.perf_counter()) or real_run(*a, **k))
    sources = {name: (track.baseline_dir / name).read_bytes() for name in track.editable}
    holder = lock_path.open("w")
    fcntl.flock(holder, fcntl.LOCK_EX)  # another trial's scored evaluation holds the machine
    out = {}
    thread = threading.Thread(target=lambda: out.update(result=backend.check(sources, tmp_path / "check")))
    thread.start()
    time.sleep(0.5)
    released = time.perf_counter()
    fcntl.flock(holder, fcntl.LOCK_UN)
    holder.close()
    thread.join(60)
    assert out["result"].ok
    assert started and min(started) >= released  # no build started while the lock was held
    assert out["result"].queue_seconds >= 0.4  # recorded, so the runner leaves it out of the wall time


def test_r5_each_batch_job_gets_its_own_balanced_recorded_order(fake_trial, tasks_root, monkeypatch):
    from akolbench.post.final_batch import balanced_order

    for n in (1, 2, 3, 15):
        order = balanced_order(n, np.random.default_rng(n))
        assert len(order) == n and abs(order.count("baseline") - order.count("candidate")) <= 1
    trial_dir = fake_trial("gs3d", "cpu-cpp", ["./bench submit"])
    seen = []
    real = local_cpu.LocalCpuBackend.evaluate
    monkeypatch.setattr(local_cpu.LocalCpuBackend, "evaluate", lambda self, s, d, plan: seen.append(plan) or real(self, s, d, plan))
    (path,) = final_batch(trial_dir.parent, tasks_root=tasks_root)
    report = json.loads(path.read_text())
    assert len(seen) == 2 and len({p.seed for p in seen}) == 1  # one shared input seed ...
    assert all(p.order is not None for p in seen)  # ... and an order of its own per job
    for entry in report["order"]:
        first = entry["first_in_repetition"]
        assert abs(first.count("baseline") - first.count("candidate")) <= 1
        result = report["all_results"]["gs3d/cpu-cpp"][entry["trial_id"]][str(entry["submission"])]
        assert [rep["order"][0] for rep in result["timed"]["reps"]] == first
        assert result["plan"]["order"] == first


# -------------------------------------------------- r6: credential paths

CANARY_PREFIX = "sk-ant-api03-"


def canary(monkeypatch) -> str:
    key = CANARY_PREFIX + os.urandom(40).hex()
    monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    return key


def masked(key: str) -> str:
    body = key[len(CANARY_PREFIX):]
    return CANARY_PREFIX + body[:4] + "*" * 24 + body[-4:]


def leaks(text: str, key: str) -> bool:
    body = key[len(CANARY_PREFIX):]
    windows = [body[i: i + 12] for i in range(0, len(body) - 11, 4)]
    return key in text or masked(key) in text or any(w in text for w in windows) or bool(re.search(r"sk-ant-api03-[A-Za-z0-9]", text))


def test_r6_redact_removes_fragments_and_masked_keys(monkeypatch):
    from akolbench.keys import redact

    key = canary(monkeypatch)
    body = key[len(CANARY_PREFIX):]
    text = f"full {key} masked {masked(key)} piece {body[10:30]} tail {body[-16:]} other sk-ant-admin01-abcdefgh"
    out = redact(text)
    assert not leaks(out, key) and "sk-ant-admin01-abcdefgh" not in out and "full [REDACTED-API-KEY]" in out


def test_r6_scaffold_retry_log_and_records_hold_no_credential(tasks_root, tmp_path, monkeypatch, capfd, caplog):
    import litellm

    from akolbench.agents import mini
    from akolbench.trial import run_trial

    caplog.set_level(logging.DEBUG)
    key = canary(monkeypatch)
    monkeypatch.setattr(mini, "RETRY_WAIT_SECONDS", 0.0, raising=False)
    monkeypatch.setenv("MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT", "2")
    calls = []

    def failing(**kwargs):
        calls.append(1)
        error = RuntimeError(f"upstream reset; echoed header x-api-key: {key}; provider says: invalid key {masked(key)}")
        error.status_code = 503
        raise error

    monkeypatch.setattr(litellm, "completion", failing)
    budgets = Budgets(steps=5, max_usd=1.0, wall_seconds=600)
    model = mini.make_model("anthropic/claude-haiku-5-5", budgets)
    folder = run_trial(task_id="gs3d", track_name="cpu-cpp", agent="mini", model="anthropic/claude-haiku-5-5", study="leak",
                       replicate=1, budgets=budgets, mini_model=model, tasks_root=tasks_root, trials_root=tmp_path / "trials")
    record = json.loads((folder / "trial.json").read_text())
    assert len(calls) == 2 and record["termination"] == "error"  # the retry path and the error path ran
    assert "RuntimeError" in caplog.text and "503" in caplog.text  # the retry was logged: type and status only
    captured = capfd.readouterr()
    for text in (captured.out, captured.err, caplog.text):
        assert not leaks(text, key)
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert not leaks(path.read_bytes().decode("utf-8", "replace"), key), path.name
    assert record["steps"] == 0 and json.loads((folder / "steps.json").read_text())["used"] == 0  # r14: rolled back


# ------------------------------------------------- r14: budget accounting


class DummyEnv:
    def __init__(self, outputs=None):
        self.outputs = outputs or {}

    def execute(self, action, cwd="", *, timeout=None):
        return {"output": self.outputs.get(action.get("command"), "ok"), "returncode": 0, "exception_info": ""}

    def get_template_vars(self, **kwargs):
        return {}

    def serialize(self):
        return {}


def scripted_turn(command, prompt_tokens=100, cost=0.01):
    usage = {"input": prompt_tokens, "output": 10, "cache_read": 0, "cache_write": 0}
    return {"role": "assistant", "content": "", "extra": {"actions": [{"command": command}], "cost": cost, "usage": usage}}


def fake_summary(monkeypatch):
    import litellm

    def completion(**kwargs):
        message = types.SimpleNamespace(content="SUMMARY.")
        usage = types.SimpleNamespace(prompt_tokens=50, completion_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)], usage=usage, model="scripted")

    monkeypatch.setattr(litellm, "completion", completion)


def make_agent(turns, budgets, env=None, on_step=None):
    from akolbench.agents.mini import TrialAgent

    return TrialAgent(DeterministicModel(outputs=turns), env or DummyEnv(), budgets=budgets, on_step=on_step or (lambda n: None),
                      excluded_seconds=lambda: 0.0, system_template="system", instance_template="{{ task }}")


def test_r14_budget_is_rechecked_after_a_compaction(monkeypatch):
    from akolbench.agents import mini

    fake_summary(monkeypatch)
    monkeypatch.setattr(mini, "cost_of", lambda model, usage: 5.0)  # the summary call is expensive
    agent = make_agent([scripted_turn(f"echo {i}") for i in range(8)],
                       Budgets(steps=20, max_usd=1.0, wall_seconds=600, compact_at_tokens=10))
    exit_info = agent.run(task="t")
    assert len(agent.compactions) == 1 and agent.cost > 1.0
    assert exit_info["exit_status"] == "CostStop" and agent.n_calls == 4  # no paid step after the money ran out


def test_r14_a_large_new_observation_triggers_compaction_before_the_request(monkeypatch):
    fake_summary(monkeypatch)
    # Every reply reports 4000 prompt tokens (below T = 5000); the output of step 4 adds about 10000 more.
    turns = [scripted_turn(command, prompt_tokens=4000) for command in ("echo 1", "echo 2", "echo 3", "big", "echo 5", "echo 6")]
    agent = make_agent(turns, Budgets(steps=6, max_usd=5.0, wall_seconds=600, compact_at_tokens=5000), env=DummyEnv({"big": "x" * 30000}))
    agent.run(task="t")
    assert agent.compactions and agent.compactions[0]["after_step"] == 4  # the request for step 5 would not fit


def test_r14_failed_api_call_rolls_back_the_published_step_count():
    published = []
    turns = [scripted_turn("echo 1"), scripted_turn("echo 2"), {"role": "assistant", "content": "",
                                                                   "extra": {"actions": [{"raise": RuntimeError("api down")}]}}]
    agent = make_agent(turns, Budgets(steps=20, max_usd=5.0, wall_seconds=600), on_step=published.append)
    with pytest.raises(RuntimeError):
        agent.run(task="t")
    assert agent.n_calls == 2 and published[-1] == 2


# --------------------------------------- r11: overhead and A/A estimator


def test_r11_overhead_goes_through_the_wakeup_stop_and_readback_path(tasks_root, tmp_path, monkeypatch):
    counts = {"inside": False, "slices": 0, "stops": 0}
    real_overhead, real_slices = protocol.Child.overhead, protocol.Buffers.read_slices
    stops: list = []

    def overhead(self, *args, **kwargs):
        counts["inside"] = True
        try:
            return real_overhead(self, *args, **kwargs)
        finally:
            counts["inside"] = False

    def slices(self, picks):
        counts["slices"] += counts["inside"]
        return real_slices(self, picks)

    spy = stop_spy(stops)

    def killpg(pgid, signum):
        before = len(stops)
        spy(pgid, signum)
        counts["stops"] += counts["inside"] and len(stops) > before

    monkeypatch.setattr(protocol.Child, "overhead", overhead)
    monkeypatch.setattr(protocol.Buffers, "read_slices", slices)
    monkeypatch.setattr(os, "killpg", killpg)
    result = evaluate(tasks_root, tmp_path / "call", "spmv", "cpu-cpp", repetitions=1)
    assert result["correct"]
    samples = protocol.OVERHEAD_SAMPLES
    assert counts["slices"] >= 2 * samples and counts["stops"] >= 2 * samples  # both children, every sample
    overhead_record = result["timed"]["overhead"]["baseline"]
    assert len(overhead_record["samples"]) == samples and overhead_record["median"] == pytest.approx(np.median(overhead_record["samples"]))


def test_r11_aa_spread_uses_the_ratio_of_medians_over_blocks(tasks_root, tmp_path, monkeypatch):
    from akolbench.post import aa

    base, cand = [1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0]
    reps = [{"baseline_seconds": b, "candidate_seconds": c} for b, c in zip(base, cand)]
    fake = types.SimpleNamespace(evaluate=lambda sources, call_dir, plan: {
        "correct": True, "speedup": 2.5, "baseline_seconds": 2.5, "flags": [], "timed": {"reps": reps}})
    monkeypatch.setattr(aa, "make_backend", lambda *a, **k: fake)
    report = aa.aa_test("gs3d", "cpu-cpp", repetitions=4, evaluations=2, tasks_root=tasks_root, out_dir=tmp_path)
    blocks = report["block_ratio_of_medians"]
    # one value per evaluation (review 2: blocks span separate evaluations), median(b)/median(c)
    assert blocks["submit"]["block_size"] == 2 and blocks["submit"]["values"] == [1.5, 1.5]
    assert blocks["final"]["block_size"] == 4 and blocks["final"]["values"] == [2.5, 2.5]
    assert report["within_evaluation_blocks"]["submit"]["values"] == [1.5, 3.5, 1.5, 3.5]  # the old statistic, kept
    assert report["estimator"].startswith("ratio of medians")
