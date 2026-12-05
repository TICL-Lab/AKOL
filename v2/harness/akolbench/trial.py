"""One trial: one agent, one task, one track, one live session.

    1. make the trial's private root and workspace (shell.py)
    2. start the judge as a separate process on a Unix socket (judge.py)
    3. run the agent through the sandboxed shell until it stops, the step
       budget is used, or a safety stop fires
    4. stop the judge, keep the final files, write trial.json

Record layout, trials/<study>/<trial_id>/:

    trial.json        identity, budgets, termination, censoring, steps,
                      tokens, cost, in-session submissions and score, judge
                      errors and flags
    prompt.md         exactly what the agent was given
    trajectory.json   every message of the session (compactions marked)
    steps.json        the step counter the judge reads for `status`
    final_workspace/  the editable files when the session ended
    judge/            the judge's private records: events.jsonl, state.json,
                      runs/NN and submissions/NN (exact sources + full result,
                      hidden sizes included)

The in-session score is feedback and the selection key; the reported time of
a trial comes from `akol final-batch` (§6).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from .agents import AgentResult, Budgets
from .agents.fake import run_fake_agent
from .judge import snapshot, SnapshotError
from .code_features import code_features
from .keys import redact
from .llm import PRICES
from .measurements import environment, evaluator_version, progress_summary, total_tokens
from .prompt import build_prompt
from .shell import SandboxedShell, make_trial_root
from .post.final_batch import _raw_of  # ties of the score: the uncapped value, as in the batch
from .taskspec import V2_ROOT, load_task

TRIALS_ROOT = V2_ROOT / "trials"


# Why: the judge must not inherit the API key unless it is the static-llm
# reviewer (which loads the key itself); so its environment is ours minus
# every variable that looks like a credential.
def _judge_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if not any(word in k.upper() for word in ("KEY", "TOKEN", "SECRET", "PASSWORD"))}


def _start_judge(task_id: str, track: str, trial_dir: Path, workspace: Path, socket_path: Path,
                 tasks_root: Path | None, machine: str | None, reviewer_model: str | None,
                 agent_token: str | None = None) -> subprocess.Popen:
    argv = [sys.executable, "-m", "akolbench.judge", "--task", task_id, "--track", track,
            "--trial-dir", str(trial_dir), "--workspace", str(workspace), "--socket", str(socket_path)]
    for flag, value in (("--tasks-root", tasks_root), ("--machine", machine), ("--reviewer-model", reviewer_model),
                        ("--agent-token", agent_token)):
        if value:
            argv += [flag, str(value)]
    process = _spawn_redacted(argv, trial_dir / "judge_stderr.txt", env=_judge_env(), cwd=V2_ROOT)
    deadline = time.time() + 120  # the judge takes the environment fingerprint before it opens the socket
    while not socket_path.exists():
        if process.poll() is not None or time.time() > deadline:
            # Why (review Astra 2, original #6): an interrupted start-up leaves
            # no judge behind and its log already redacted.
            _stop_process(process)
            raise RuntimeError(f"the judge did not start; see {trial_dir / 'judge_stderr.txt'}")
        time.sleep(0.05)
    return process


# Why (review Astra 2, original #6): the judge's stdout and stderr never
# reach the disk unfiltered. They go to a pipe; a thread reads it line by
# line and writes each line through `keys.redact` (a static-llm reviewer
# loads the key inside the judge, and a provider traceback can quote it).
# Before, the stream went straight to the file and was redacted only after
# the judge exited, so a crash or an interrupted start-up left it raw.
def _spawn_redacted(argv: list[str], log_path: Path, *, env: dict[str, str], cwd: Path) -> subprocess.Popen:
    import threading

    process = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               cwd=cwd)

    # If writing fails, the pipe is still drained, so the judge never blocks on a full pipe.
    def pump() -> None:
        log = None
        try:
            log = log_path.open("w", encoding="utf-8")
        except OSError:
            pass
        for line in iter(process.stdout.readline, b""):
            if log is not None:
                try:
                    log.write(redact(line.decode("utf-8", "replace")))
                    log.flush()
                except Exception:  # noqa: BLE001 - keep draining
                    log = None
        if log is not None:
            log.close()
        process.stdout.close()

    thread = threading.Thread(target=pump, name="judge-log", daemon=True)
    thread.start()
    process.log_thread = thread  # type: ignore[attr-defined]
    return process


def _stop_process(process: subprocess.Popen, timeout: float = 10.0) -> None:
    if process.poll() is None:
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    thread = getattr(process, "log_thread", None)
    if thread is not None:
        thread.join(timeout=10)


def _git_commit() -> str | None:
    done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=V2_ROOT, capture_output=True, text=True)
    return done.stdout.strip() or None


# Why: queue waits and build time are not the agent's; the judge logs them
# and the runner subtracts them from the wall-time safety stop (§8). So is
# the time the judge spends on measurement-only work (extra workloads, the
# baseline's hidden errors, the determinism repeats): recording more must
# not shorten the agent's session. The candidate's own call seconds inside
# that work are not excluded (`measurement_excluded_seconds`).
def _excluded_seconds(trial_dir: Path) -> float:
    total = 0.0
    try:
        for line in (trial_dir / "judge" / "events.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            total += float(row.get("queue_seconds") or 0.0) + float(row.get("build_seconds") or 0.0)
            # Only the judge's share of the measurement-only time: the seconds
            # the candidate's code ran inside it stay in the agent's active
            # time (review overnight 2). Older records have only the total.
            share = row.get("measurement_excluded_seconds", row.get("measurement_seconds"))
            total += float(share or 0.0)
            total += float(row.get("excluded_seconds") or 0.0)  # a judge error's whole request (review Astra #2)
            total += float(row.get("jit_seconds") or 0.0)  # JIT languages only (time-budget rule 2)
    except OSError:
        pass
    return total


# Which seconds the wall-time safety stop leaves out (EXPERIMENT_DESIGN §8:
# "Queue, rate-limit and API waits are excluded, and so is build or JIT
# time"). Recorded in every trial.json so a table can tell which rule a
# session ran under. Records without the field ran under rule 1.
#   1: API time, judge queue waits, judge builds (check and evaluate), the
#      judge's own measurement-only work, a judge error's whole request.
#   2: rule 1, plus JIT time on JIT-language tracks (each candidate process's
#      first load reply and first kernel call; an upper bound). For C++
#      tracks rules 1 and 2 give the same stop.
# Not excluded under either rule: builds the agent runs in its own shell.
TIME_BUDGET_RULE = {
    "version": 2,
    "excluded_from_wall_stop": [
        "API time (model calls)", "judge queue waits", "judge builds (check and evaluate)",
        "judge measurement-only work", "a judge error's whole request",
        "JIT time on JIT-language tracks (first load and first kernel call of each candidate process; an upper bound)",
    ],
    "not_excluded": ["builds and runs the agent starts in its own shell"],
    "design": "EXPERIMENT_DESIGN.md §8, Binding budget",
}


class StudyBudgetReached(Exception):
    """The study has spent its dollar limit; no new trial may start."""


# Why: the per-trial dollar stop bounds one trial, not a study of hundreds.
# The spend is read from the records themselves (trial.json), so it survives
# restarts and counts trials started by any process. A trial whose cost is
# unknown (a model without a price) counts as zero and is reported.
def study_spend(study_dir: Path) -> tuple[float, int]:
    """Summed cost_usd of the study's finished trials, and how many have no cost."""
    total, unknown = 0.0, 0
    for trial_file in sorted(study_dir.glob("*/trial.json")):
        try:
            cost = json.loads(trial_file.read_text(encoding="utf-8")).get("cost_usd")
        except (OSError, ValueError):
            cost = None
        if isinstance(cost, (int, float)):
            total += float(cost)
        else:
            unknown += 1
    return total, unknown


def run_trial(
    *, task_id: str, track_name: str, agent: str, model: str | None, study: str, replicate: int,
    budgets: Budgets, fake_script: list[str] | None = None, mini_model: Any = None,
    tasks_root: Path | None = None, trials_root: Path | None = None, machine: str | None = None,
    reviewer_model: str | None = None, study_max_usd: float | None = None, concurrency: str | None = None,
) -> Path:
    """Run one trial and return its record directory. With `study_max_usd`, refuse
    to start (StudyBudgetReached, nothing written) once the study has spent that much.

    `concurrency` ("serial" or "screening, parallel", see session_lock) holds
    the machine's session lock for the whole trial and records the mode in
    trial.json. None (library calls and tests): no lock, recorded as such;
    `akol trial` always passes a mode, "serial" unless asked otherwise."""
    if concurrency is None:
        return _run_trial(task_id=task_id, track_name=track_name, agent=agent, model=model, study=study,
                          replicate=replicate, budgets=budgets, fake_script=fake_script, mini_model=mini_model,
                          tasks_root=tasks_root, trials_root=trials_root, machine=machine, reviewer_model=reviewer_model,
                          study_max_usd=study_max_usd,
                          session={"mode": None, "scored": False, "session_lock": None, "lock_wait_seconds": 0.0,
                                   "note": "no session lock: library call"})
    from .session_lock import session_slot

    with session_slot(concurrency) as session:
        return _run_trial(task_id=task_id, track_name=track_name, agent=agent, model=model, study=study,
                          replicate=replicate, budgets=budgets, fake_script=fake_script, mini_model=mini_model,
                          tasks_root=tasks_root, trials_root=trials_root, machine=machine, reviewer_model=reviewer_model,
                          study_max_usd=study_max_usd, session=session)


def _run_trial(
    *, task_id: str, track_name: str, agent: str, model: str | None, study: str, replicate: int,
    budgets: Budgets, fake_script: list[str] | None, mini_model: Any, tasks_root: Path | None,
    trials_root: Path | None, machine: str | None, reviewer_model: str | None, study_max_usd: float | None,
    session: dict[str, Any],
) -> Path:
    if study_max_usd is not None:
        spent, unknown = study_spend((trials_root or TRIALS_ROOT) / study)
        if spent >= study_max_usd:
            raise StudyBudgetReached(
                f"study {study!r} has spent {spent:.2f} USD of its {study_max_usd:.2f} USD limit "
                f"({unknown} trial(s) with unknown cost not counted): not starting a new trial")
    task = load_task(task_id, tasks_root)
    track = task.tracks[track_name]
    trial_id = f"{task_id}-{track_name}-{agent}-r{replicate}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    trial_dir = (trials_root or TRIALS_ROOT) / study / trial_id
    trial_dir.mkdir(parents=True)
    paths = make_trial_root(task, track)
    prompt = build_prompt(task, track, budgets.steps)
    (trial_dir / "prompt.md").write_text(prompt, encoding="utf-8")
    record: dict[str, Any] = {
        "trial_id": trial_id, "study": study, "task": task_id, "track": track_name, "backend": track.backend,
        "pair": task.pair, "role": task.role, "difficulty": task.difficulty,
        "agent": agent, "model_requested": model, "replicate": replicate,
        "budgets": vars(budgets), "caps": {"runs": task.caps["runs"], "submits": task.caps["submits"]},
        "harness_commit": _git_commit(), "host": platform.node(), "started": time.time(),
        "concurrency": session, "time_budget_rule": TIME_BUDGET_RULE,
    }

    def on_step(used: int) -> None:
        (trial_dir / "steps.json").write_text(json.dumps({"used": used, "limit": budgets.steps}), encoding="utf-8")

    on_step(0)
    shell = SandboxedShell(paths, track, private=[task.root.parent, trial_dir])
    try:
        judge = _start_judge(task_id, track_name, trial_dir, paths.workspace, paths.socket, tasks_root, machine, reviewer_model,
                             agent_token=shell.token)
    except Exception:
        shell.close()
        shutil.rmtree(paths.root, ignore_errors=True)
        raise
    try:
        trajectory = trial_dir / "trajectory.json"
        excluded = lambda: _excluded_seconds(trial_dir)  # noqa: E731
        if agent == "fake":
            result = run_fake_agent(fake_script or [], prompt, shell, budgets, trajectory, on_step, excluded)
        elif agent == "mini":
            from .agents.mini import run_mini_agent

            result = run_mini_agent(model or "", prompt, shell, budgets, trajectory, on_step, excluded, model=mini_model)
        else:
            raise ValueError(f"unknown agent {agent!r}; use mini or fake")
    except Exception as error:
        result = AgentResult(termination="error", steps=0, cost_usd=None, tokens={}, error=redact(f"{type(error).__name__}: {error}")[:2000])
    finally:
        record["processes_killed_at_end"] = shell.close()  # nothing the agent started survives the trial
        _stop_process(judge, timeout=600)  # an evaluation in flight is allowed to finish and be recorded
        _redact_file(trial_dir / "judge_stderr.txt")  # already redacted line by line; kept as a second pass
        _keep_final_files(paths.workspace, track.editable, trial_dir)
        shutil.rmtree(paths.root, ignore_errors=True)

    # Why (review Astra 2, #4): `final_batch` finds trials only through
    # */trial.json. The core record (the session, its judged versions and its
    # evaluator identity) is written first; the optional analysis fields are
    # then added one bounded step at a time and the file is replaced
    # atomically, so an extractor that raises or hangs cannot remove a
    # finished trial from the study.
    record.update(_session_summary(trial_dir, result))
    record.update(_identity_summary(trial_dir, task, track))
    _write_record(trial_dir, record)
    failures: dict[str, str] = {}
    try:
        record.update(_measurement_summary(trial_dir, result, record, prompt, task, track, model, failures))
    except Exception as error:  # noqa: BLE001 - optional analysis: the core record stands
        failures["measurement_summary"] = type(error).__name__
    if failures:
        record["post_trial_errors"] = failures
    _write_record(trial_dir, record)
    return trial_dir


# Why: per_step commands and final_response are model text, which may quote
# a key; the whole record passes through the same redaction as the trajectory.
# Written to a temporary file in the same folder and renamed over trial.json:
# a reader sees the old or the new record, never half of one.
def _write_record(trial_dir: Path, record: dict[str, Any]) -> None:
    text = redact(json.dumps(record, indent=2, default=str))
    temporary = trial_dir / f".trial.json.{os.getpid()}.tmp"
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, trial_dir / "trial.json")


# The session's evaluator: the judge's snapshot from state.json when it has
# one (review overnight 2, #2); otherwise the files on disk at trial end,
# labelled so (the final batch does not accept that as verified).
def _identity_summary(trial_dir: Path, task: Any, track: Any) -> dict[str, Any]:
    session = _session_evaluator(trial_dir)
    if session is not None:
        return {"evaluator": session, "evaluator_source": "judge snapshot"}
    failures: dict[str, str] = {}
    found = _bounded(failures, "evaluator", lambda: evaluator_version(str(task.root), str(track.root)))
    return {"evaluator": found, "evaluator_source": "files on disk at trial end"}


POST_TRIAL_STEP_SECONDS = 60.0  # time limit of each optional step after a trial


def _bounded(failures: dict[str, str], name: str, step: Any) -> Any:
    from .judge import _guarded

    return _guarded(failures, name, step, seconds=POST_TRIAL_STEP_SECONDS)


# Why: everything below is recorded for analysis only ("we can always cut
# but we cannot remeasure"): per-step tokens, dollars and times, the
# best-so-far curves, the first correct version, the environment, the
# evaluator hashes, the prompt and the agent's last reply.
def _measurement_summary(trial_dir: Path, result: AgentResult, record: dict[str, Any], prompt: str, task: Any,
                         track: Any, model: str | None, failures: dict[str, str] | None = None) -> dict[str, Any]:
    failures = {} if failures is None else failures
    started = float(record["started"])
    judge_seconds: dict[int, float] = {}
    try:
        for line in (trial_dir / "judge" / "events.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("event") in ("run", "submit") and row.get("agent_step") is not None:
                judge_seconds[int(row["agent_step"])] = judge_seconds.get(int(row["agent_step"]), 0.0) + float(row.get("evaluation_seconds") or 0.0)
    except (OSError, ValueError):
        pass
    per_step = [dict(step, wall_seconds=((step.get("ended") or step["started"]) - step["started"]),
                     judge_evaluation_seconds=judge_seconds.get(int(step["step"]), 0.0)) for step in result.per_step]
    judged = [*record.get("runs", []), *record.get("submissions", [])]
    final_sources = {str(p.relative_to(trial_dir / "final_workspace")): p.read_bytes()
                     for p in sorted((trial_dir / "final_workspace").rglob("*")) if p.is_file()}
    starter = {name: (track.baseline_dir / name).read_bytes() for name in track.editable if (track.baseline_dir / name).is_file()}
    tokens = dict(result.tokens or {})
    # Optional analysis: each step is guarded and time-limited (review Astra 2, #4).
    progress = _bounded(failures, "progress", lambda: progress_summary(
        per_step=per_step, runs=record.get("runs", []), submissions=record.get("submissions", []),
        compactions=result.compactions or [], started=started))
    features = _bounded(failures, "final_workspace_code_features",
                        lambda: code_features(final_sources, starter) if final_sources else None)
    machine = _bounded(failures, "environment", lambda: environment(backend=track.backend))
    at_end = _bounded(failures, "evaluator_at_trial_end", lambda: evaluator_version(str(task.root), str(track.root)))
    return {
        "tokens_total": total_tokens(tokens),
        "agent_seconds": float(record["ended"]) - started,
        "api_seconds": result.api_seconds,
        "active_seconds": result.active_seconds,
        "evaluation_seconds": sum(float(e.get("evaluation_seconds") or 0.0) for e in judged),
        "measurement_seconds": sum(float(e.get("measurement_seconds") or 0.0) for e in judged),
        "prices_usd_per_million_tokens": PRICES.get(model or ""),
        "cost_source": "akolbench/models.yaml price table x token counts (not the provider's invoice)",
        "per_step": per_step,
        "progress": progress,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "final_response": result.final_response,
        "final_workspace_code_features": features,
        "environment": machine,
        # The session's evaluator (`evaluator`, `evaluator_source`) is in the
        # core record; the files on disk at trial end are kept apart.
        "evaluator_at_trial_end": at_end,
    }


def _session_evaluator(trial_dir: Path) -> dict[str, Any] | None:
    try:
        found = json.loads((trial_dir / "judge" / "state.json").read_text(encoding="utf-8")).get("evaluator")
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None


# Why: the judge's stderr is an unfiltered sink (a static-llm reviewer loads
# the key in the judge process, and a provider traceback can quote it). It is
# rewritten through the same redaction as every other record once the judge
# has exited.
def _redact_file(path: Path) -> None:
    try:
        text = path.read_bytes().decode("utf-8", "replace")
    except OSError:
        return
    clean = redact(text)
    if clean != text:
        path.write_text(clean, encoding="utf-8")


def _keep_final_files(workspace: Path, editable: list[str], trial_dir: Path) -> None:
    try:
        for relative, data in snapshot(workspace, editable).items():
            target = trial_dir / "final_workspace" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    except SnapshotError as error:
        (trial_dir / "final_workspace_error.txt").write_text(str(error), encoding="utf-8")


# Why: the in-session score follows §10 already (capped at the baseline;
# failed = 1.0; a censored trial keeps its best valid submission so far).
def _session_summary(trial_dir: Path, result: AgentResult) -> dict[str, Any]:
    state_file = trial_dir / "judge" / "state.json"
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {"checks": 0, "runs": [], "submissions": []}
    judge_errors = state.get("judge_errors", [])
    correct = [s for s in state["submissions"] if s["correct"]]
    best = max(correct, key=lambda s: (s["score"], _raw_of(s))) if correct else None
    return {
        "ended": time.time(),
        "termination": result.termination,
        "censored": result.censored,
        "infrastructure_error": result.error,
        "steps": result.steps,
        "tokens": result.tokens,
        "cost_usd": result.cost_usd,
        "model_returned": result.model_returned,
        "compactions": result.compactions,
        "checks": state["checks"],
        "runs": state["runs"],
        "submissions": state["submissions"],
        # For the rerun rule (design section 11): every failure of the judge
        # itself, and every flag raised on a run or submission.
        "judge_errors": judge_errors,
        "judge_error_count": len(judge_errors),
        "flags": sorted({flag for entry in [*state["runs"], *state["submissions"]] for flag in entry.get("flags", [])}),
        "in_session_best_submission": best["number"] if best else None,
        "in_session_score": best["score"] if best else 1.0,  # the judge's score rule (regimes included)
    }
