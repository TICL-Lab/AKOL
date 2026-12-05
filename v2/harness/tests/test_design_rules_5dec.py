"""Design rules applied 5 Dec: randomized interleaved trial order (EXPERIMENT_DESIGN
§8, Order), one scored session at a time (v2/DESIGN.md; session_lock), and JIT
time left out of the wall-time stop (EXPERIMENT_DESIGN §8, Binding budget)."""

import json
import multiprocessing
import os
import subprocess
import sys
from pathlib import Path

import pytest

from akolbench import cli, session_lock, trial
from akolbench.agents import Budgets
from akolbench.backends import local_cpu
from akolbench.protocol import Child
from akolbench.screen_order import screen_plan, trial_order
from akolbench.session_lock import PARALLEL, SERIAL, SessionBusy, session_slot

HARNESS = Path(__file__).resolve().parent.parent
MODELS = ["m-haiku", "m-sonnet", "m-opus"]
TASKS = ["p5", "p7"]


# ------------------------------------------------------------- trial order

def test_order_covers_every_cell_once_in_replicate_rounds():
    order = trial_order(MODELS, TASKS, 4, seed=11)
    cells = [(r["model"], r["task"], r["replicate"]) for r in order]
    assert sorted(cells) == sorted((m, t, r) for m in MODELS for t in TASKS for r in range(1, 5))
    assert [r["index"] for r in order] == list(range(1, 25))
    # Blocked by replicate: round r is positions 6(r-1)+1 .. 6r and holds every (model, task) once.
    for rep in range(1, 5):
        block = order[(rep - 1) * 6: rep * 6]
        assert {r["replicate"] for r in block} == {rep}
        assert sorted((r["model"], r["task"]) for r in block) == sorted((m, t) for m in MODELS for t in TASKS)


def test_order_is_reproducible_from_the_seed_and_not_fixed():
    assert trial_order(MODELS, TASKS, 4, seed=5) == trial_order(MODELS, TASKS, 4, seed=5)
    orders = {tuple((r["model"], r["task"]) for r in trial_order(MODELS, TASKS, 4, seed=s)) for s in range(20)}
    assert len(orders) > 15
    fixed = [(m, t) for _ in range(4) for m in MODELS for t in TASKS]  # the old nested loops
    assert sum(list(o) == fixed for o in orders) <= 1


def test_order_interleaves_models():
    # No model's sessions run as one block: in every seed tried, some model
    # change happens inside each round (the old script ran one model per worker).
    for seed in range(10):
        order = trial_order(MODELS, TASKS, 2, seed=seed)
        models = [r["model"] for r in order]
        assert len({m for m in models[:6]}) == 3
        assert any(a != b for a, b in zip(models, models[1:]))


def test_order_rejects_bad_input():
    for args in ((MODELS, TASKS, 0), ([], TASKS, 1), (MODELS, [], 1), (["a", "a"], TASKS, 1)):
        with pytest.raises(ValueError):
            trial_order(*args, seed=1)


def test_plan_records_the_seed_and_how_to_reproduce():
    plan = screen_plan(MODELS, TASKS, 2)
    assert isinstance(plan["seed"], int)
    assert plan["order"] == trial_order(MODELS, TASKS, 2, plan["seed"])
    assert f"--seed {plan['seed']}" in plan["reproduce"]


def test_cli_screen_order_prints_seed_and_writes_plan(tmp_path, capsys):
    cli.main(["screen-order", "--models", *MODELS, "--tasks", *TASKS, "--reps", "2", "--seed", "42",
              "--json", str(tmp_path / "plan.json"), "--study", "s", "--concurrency", "serial"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "# seed 42"
    rows = [line.split("\t") for line in lines[1:]]
    expected = trial_order(MODELS, TASKS, 2, 42)
    assert rows == [[str(r["index"]), r["model"], r["task"], str(r["replicate"])] for r in expected]
    plan = json.loads((tmp_path / "plan.json").read_text())
    assert plan["seed"] == 42 and plan["order"] == expected and plan["concurrency"] == "serial" and plan["study"] == "s"


# The screen script, with a stand-in interpreter: `screen-order` runs for real,
# `trial` and `recall` are only logged (no API call, no session).
def _run_screen(tmp_path: Path, **env: str) -> tuple[list[list[str]], Path]:
    calls = tmp_path / "calls.txt"
    fake = tmp_path / "fakepy"
    fake.write_text(
        "#!/bin/bash\n"
        f'if [ "$3" = screen-order ]; then exec {sys.executable} "$@"; fi\n'
        f'echo "$*" >> {calls}\n')
    fake.chmod(0o755)
    logs, trials = tmp_path / "logs", tmp_path / "trials"
    done = subprocess.run(["bash", str(HARNESS / "scripts" / "run_screen.sh")], capture_output=True, text=True, timeout=120,
                          env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "PYTHON": str(fake),
                               "LOGS": str(logs), "TRIALS": str(trials), "REPS": "2", **env})
    assert done.returncode == 0, done.stderr
    rows = [line.split() for line in calls.read_text().splitlines()]
    return rows, logs


def _trial_rows(rows):
    out = []
    for row in rows:
        if "trial" in row:
            out.append((row[row.index("--model") + 1], row[row.index("--task") + 1], int(row[row.index("--replicate") + 1]),
                        "--parallel-screening" in row))
    return out


def test_run_screen_serial_by_default_follows_the_seeded_order(tmp_path):
    rows, logs = _run_screen(tmp_path, SEED="9")
    trials = _trial_rows(rows)
    models = ["anthropic/claude-haiku-5-5", "anthropic/claude-sonnet-5-5", "anthropic/claude-opus-5-5"]
    expected = trial_order(models, ["p5-mpspmv", "p7-sptrsv"], 2, 9)
    assert [(m, t, r) for m, t, r, _ in trials] == [(r["model"], r["task"], r["replicate"]) for r in expected]
    assert not any(parallel for *_, parallel in trials)
    # recall runs before the first session
    assert "recall" in rows[0]
    plan = json.loads(next(logs.glob("plan-*.json")).read_text())
    assert plan["seed"] == 9 and plan["concurrency"] == "serial" and plan["study"] == "screen4-cpu"
    copy = next((tmp_path / "trials" / "screen4-cpu").glob("screen_plan-*.json"))
    assert json.loads(copy.read_text()) == plan
    assert "seed 9" in (logs / "done.log").read_text()


def test_run_screen_parallel_marks_trials_as_screening(tmp_path):
    rows, logs = _run_screen(tmp_path, SEED="9", PARALLEL="3")
    trials = _trial_rows(rows)
    assert len(trials) == 12 and all(parallel for *_, parallel in trials)
    assert len({(m, t, r) for m, t, r, _ in trials}) == 12
    plan = json.loads(next(logs.glob("plan-*.json")).read_text())
    assert plan["concurrency"] == "screening, parallel (3 workers)"


def test_run_screen_fresh_seed_is_recorded(tmp_path):
    rows, logs = _run_screen(tmp_path)
    plan = json.loads(next(logs.glob("plan-*.json")).read_text())
    models = ["anthropic/claude-haiku-5-5", "anthropic/claude-sonnet-5-5", "anthropic/claude-opus-5-5"]
    expected = trial_order(models, ["p5-mpspmv", "p7-sptrsv"], 2, plan["seed"])
    assert [(m, t, r) for m, t, r, _ in _trial_rows(rows)] == [(r["model"], r["task"], r["replicate"]) for r in expected]


# ------------------------------------------------------------ session lock

def _try(path: str, mode: str, queue) -> None:
    try:
        with session_slot(mode, wait=False, lock_path=Path(path)):
            queue.put("got")
    except SessionBusy:
        queue.put("busy")


def _other_process(path: Path, mode: str) -> str:
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=_try, args=(str(path), mode, queue))
    process.start()
    process.join(60)
    return queue.get(timeout=5)


def test_serial_session_has_the_machine_alone(tmp_path):
    path = tmp_path / "session.lock"
    with session_slot(SERIAL, lock_path=path) as slot:
        assert slot["mode"] == SERIAL and slot["scored"] is True
        assert _other_process(path, SERIAL) == "busy"
        assert _other_process(path, PARALLEL) == "busy"
    assert _other_process(path, SERIAL) == "got"


def test_parallel_sessions_share_but_keep_serial_out(tmp_path):
    path = tmp_path / "session.lock"
    with session_slot(PARALLEL, lock_path=path) as slot:
        assert slot["scored"] is False
        assert _other_process(path, PARALLEL) == "got"
        assert _other_process(path, SERIAL) == "busy"


def test_unknown_session_mode_is_refused(tmp_path):
    with pytest.raises(ValueError):
        with session_slot("parallel", lock_path=tmp_path / "x"):
            pass


def test_cli_trial_is_serial_unless_parallel_screening_is_asked(monkeypatch, tmp_path):
    seen = []

    def fake_run_trial(**kwargs):
        seen.append(kwargs["concurrency"])
        folder = tmp_path / str(len(seen))
        folder.mkdir()
        (folder / "trial.json").write_text("{}")
        return folder

    monkeypatch.setattr(trial, "run_trial", fake_run_trial)
    base = ["trial", "--task", "t", "--track", "k", "--model", "m", "--steps", "1", "--max-usd", "1"]
    cli.main(base)
    cli.main([*base, "--parallel-screening"])
    assert seen == [SERIAL, PARALLEL]


def test_cli_final_batch_takes_the_machine_alone(monkeypatch, tmp_path):
    from akolbench.post import final_batch as fb

    path = tmp_path / "session.lock"
    monkeypatch.setattr(session_lock, "SESSION_LOCK", path)
    states = []

    def fake_final_batch(study_dir, **kwargs):
        states.append(_other_process(path, PARALLEL))
        return []

    monkeypatch.setattr(fb, "final_batch", fake_final_batch)
    cli.main(["final-batch", str(tmp_path)])
    assert states == ["busy"]


def test_trial_records_concurrency_and_time_budget_rule(tasks_root, tmp_path, monkeypatch):
    monkeypatch.setattr(session_lock, "SESSION_LOCK", tmp_path / "session.lock")
    kwargs = dict(task_id="spmv", track_name="cpu-cpp", agent="fake", model=None, study="t", replicate=1,
                  budgets=Budgets(steps=3, max_usd=1.0, wall_seconds=600), fake_script=["./bench status"],
                  tasks_root=tasks_root, trials_root=tmp_path / "trials")
    serial = json.loads((trial.run_trial(**kwargs, concurrency=SERIAL) / "trial.json").read_text())
    assert serial["concurrency"]["mode"] == SERIAL and serial["concurrency"]["scored"] is True
    assert serial["time_budget_rule"]["version"] == 2
    parallel = json.loads((trial.run_trial(**kwargs, concurrency=PARALLEL) / "trial.json").read_text())
    assert parallel["concurrency"]["mode"] == "screening, parallel" and parallel["concurrency"]["scored"] is False
    library = json.loads((trial.run_trial(**kwargs) / "trial.json").read_text())
    assert library["concurrency"]["mode"] is None and library["concurrency"]["scored"] is False


# ----------------------------------------------------- JIT and the wall stop

class _Stub:
    def __init__(self, load=None, kernel=None):
        self.first_load_seconds, self.first_kernel_seconds = load, kernel


def test_child_records_first_load_and_first_kernel_call(monkeypatch):
    child = Child.__new__(Child)
    child.busy_seconds, child.first_load_seconds, child.first_kernel_seconds = 0.0, None, None
    clock = iter([0.0, 2.0, 10.0, 10.5, 20.0, 23.0, 30.0, 30.1, 40.0, 41.0])
    monkeypatch.setattr("akolbench.protocol.time.monotonic", lambda: next(clock))
    monkeypatch.setattr(Child, "_command", lambda self, word, expect, timeout: None)
    child.command("load /m1", "loaded", 1)   # 2.0 s
    child.command("empty", "done", 1)        # 0.5 s: not a kernel call
    child.command("go", "done", 1)           # 3.0 s: first kernel call
    child.command("load /m2", "loaded", 1)   # later load: not recorded
    child.command("go", "done", 1)           # later call: not recorded
    assert child.first_load_seconds == 2.0 and child.first_kernel_seconds == 3.0
    assert child.busy_seconds == pytest.approx(2.0 + 0.5 + 3.0 + 0.1 + 1.0)


def test_jit_seconds_only_for_jit_languages():
    backend = local_cpu.LocalCpuBackend.__new__(local_cpu.LocalCpuBackend)
    backend._candidates = [_Stub(1.0, 2.0), _Stub(0.5, None), _Stub()]
    backend.track = type("T", (), {"language": "Python"})()
    assert backend._candidate_jit_seconds() == pytest.approx(3.5)
    backend.track = type("T", (), {"language": "C++"})()
    assert backend._candidate_jit_seconds() == 0.0


def test_wall_stop_leaves_out_logged_jit_seconds(tmp_path):
    (tmp_path / "judge").mkdir()
    rows = [{"event": "submit", "queue_seconds": 1.0, "build_seconds": 2.0, "measurement_excluded_seconds": 0.5,
             "jit_seconds": 4.0},
            {"event": "run", "queue_seconds": 0.0, "build_seconds": 1.0}]  # an older row: no jit field
    (tmp_path / "judge" / "events.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    assert trial._excluded_seconds(tmp_path) == pytest.approx(8.5)


TRACK_PYTHON = local_cpu.V2_ROOT / ".track-envs" / "cpu-python" / "bin" / "python"


@pytest.mark.parametrize("track, jit", [
    pytest.param("cpu-python", True, marks=pytest.mark.skipif(not TRACK_PYTHON.exists(), reason="no cpu-python track env")),
    ("cpu-cpp", False),
])
def test_judge_logs_jit_seconds_per_language(fake_trial, track, jit):
    trial_dir = fake_trial("spmv", track, ["./bench submit"])
    events = [json.loads(line) for line in (trial_dir / "judge" / "events.jsonl").read_text().splitlines()]
    submit = next(e for e in events if e.get("event") == "submit")
    assert "jit_seconds" in submit
    assert (submit["jit_seconds"] > 0) is jit
