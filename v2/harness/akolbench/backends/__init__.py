"""Judge backends: where and how a candidate is checked and evaluated.

    local-cpu    builds and really executes on this machine (cpu-* tracks)
    static-llm   no GPU here: deepest static check + a SIMULATED LLM review
    gpu          the H200 path; interface only, raises NotImplementedError

Every backend offers the same two calls:

    check(sources, call_dir)            -> CheckResult   (compile/load only)
    evaluate(sources, call_dir, plan)   -> dict          (full private result)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..taskspec import Task, Track


@dataclass
class CheckResult:
    ok: bool
    log: str  # compiler or parser output; contains no judge data
    depth: str  # what was actually checked, logged per §5 ("check depth differs")
    build_seconds: float = 0.0
    queue_seconds: float = 0.0  # wait for the machine-wide judge lock (left out of the agent's wall time)


class InfrastructureError(Exception):
    """The judge itself failed (the baseline was wrong, crashed or could not
    be timed). Never the agent's fault: the call does not count against a cap
    and is recorded so the rerun rule (design section 11) can be applied."""


@dataclass
class Plan:
    """What one evaluation does. Built by the judge, never shown to the agent."""

    seed: int  # seeds the sampler: fresh per call, shared within a final batch
    hidden_sizes: list[dict[str, int]]
    timed_sizes: dict[str, int]
    repetitions: int
    extra: dict[str, Any] = field(default_factory=dict)
    # Extra timed sizes, measured after the scored timing and never scored:
    # [{"name": str, "sizes": {...}, "repetitions": int}]. Empty = none.
    workloads: list[dict[str, Any]] = field(default_factory=list)
    # Who goes first in each scored repetition ("baseline" or "candidate"),
    # one entry per repetition. None: drawn from the seed's order stream (the
    # judge). The final batch gives every job its own balanced order, so jobs
    # that share the seed do not share a first/second-position pattern.
    order: list[str] | None = None
    # Scored regimes (task.yaml `scored_regimes`), timed after the scored call
    # with the same protocol and scored with it:
    # [{"name": str, "sizes": {...}, "repetitions": int, "order": list | None}].
    # Empty = the task is scored on its one timed call.
    regimes: list[dict[str, Any]] = field(default_factory=list)
    # A judge request must be answered before the agent's bench command is
    # killed (judge.REQUEST_* constants). None (final batch, A/A, recall):
    # no limit. `deadline_seconds` counts from the moment the machine lock is
    # held; `max_queue_seconds` bounds the wait for that lock; and lock wait
    # plus evaluation stay within `budget_seconds` (a long wait shortens the
    # deadline; if that shortened deadline is what stops the scored part, the
    # request is a judge error, not the candidate's failure).
    deadline_seconds: float | None = None
    max_queue_seconds: float | None = None
    budget_seconds: float | None = None
    # Why (review Astra 2, #2): one absolute time.monotonic() value, set by
    # the judge from the request's arrival, by which every piece of the
    # backend's work (judge-owned included: the starter's build and calls,
    # reference generation, the oracle's check, the validation of failed
    # hidden cases) has ended, so the reply leaves in time. Judge-owned work
    # does not use up the candidate's deadline; if this limit is what stops
    # the scored part, the request is a judge error (no cap). None: no limit.
    judge_deadline: float | None = None


STREAMS = ("sizes", "hidden_inputs", "timed_inputs", "slices", "order",
           # measurement-only streams; appended, so the first five are unchanged
           "workload_inputs", "workload_slices", "workload_order", "extra_slices",
           # scored regimes; appended, so every stream above is unchanged
           "regime_inputs", "regime_slices", "regime_order",
           # the determinism repeats' own fresh case (review 2, #8); appended
           "determinism_inputs",
           # the physical order of scored regimes 2..k (review Astra #3); appended
           "regime_physical_order",
           # where the scored call (regime 1) runs among the regimes (review Astra 2, §2.3); appended
           "primary_position")


# Why: one seed, but an independent random stream per purpose. A candidate
# that recovered the generator state from its hidden inputs could otherwise
# predict the timed inputs and the slices the judge will read back.
def streams(seed: int) -> dict[str, "np.random.Generator"]:
    import numpy as np

    children = np.random.SeedSequence(seed).spawn(len(STREAMS))
    return {name: np.random.default_rng(child) for name, child in zip(STREAMS, children)}


# Why: one way to turn a seed into a plan, so the judge, the final batch and
# the A/A test draw hidden sizes identically (and a shared seed means a
# shared hidden test set and a shared timed size).
def draw_plan(task: Task, seed: int, repetitions: int) -> Plan:
    from ..oracle_api import draw_hidden_sizes, draw_large_hidden_sizes, draw_timed_sizes

    rng = streams(seed)["sizes"]
    hidden = [draw_hidden_sizes(task, rng) for _ in range(task.hidden_cases)]
    hidden += [draw_large_hidden_sizes(task, rng) for _ in range(task.hidden_large_cases)]
    workload_reps = min(repetitions, int(task.repetitions.get("workload", 3)))
    workloads = [{"name": name, "sizes": dict(sizes), "repetitions": workload_reps} for name, sizes in task.workloads.items()
                 if name not in task.scored_regimes]
    timed = draw_timed_sizes(task, rng)
    # Sizes a workload draws per call (sizes.workload_range), drawn after the
    # timed size from the same stream, so every earlier draw is unchanged and
    # a task without ranges plans exactly as before.
    drawn = {name: {key: int(rng.integers(low, high + 1)) for key, (low, high) in sizes.items()}
             for name, sizes in task.workload_ranges.items()}
    for workload in workloads:
        workload["sizes"] |= drawn.get(workload["name"], {})
    # A regime is the call's drawn timed size with the regime's override on
    # top, so a regime's size moves from call to call like the scored call's;
    # a regime that overrides a size with a range draws that size per call.
    regime_reps = min(repetitions, int(task.repetitions.get("regime", repetitions)))
    regimes = [{"name": name, "sizes": timed | task.workload_overrides[name] | drawn.get(name, {}),
                "repetitions": regime_reps, "order": None}
               for name in task.scored_regimes]
    return Plan(seed=seed, hidden_sizes=hidden, timed_sizes=timed, repetitions=repetitions,
                workloads=workloads if workload_reps > 0 else [], regimes=regimes)


class Backend(Protocol):
    name: str

    def check(self, sources: dict[str, bytes], call_dir: Path) -> CheckResult: ...

    def evaluate(self, sources: dict[str, bytes], call_dir: Path, plan: Plan) -> dict[str, Any]: ...


# Why: the track names its backend; the judge never branches on language.
def make_backend(task: Task, track: Track, *, reviewer_model: str | None = None, machine: dict | None = None,
                 private_dirs: list[Path] | None = None) -> Backend:
    if track.backend == "local-cpu":
        from .local_cpu import LocalCpuBackend

        return LocalCpuBackend(task, track, machine=machine, private_dirs=private_dirs)
    if track.backend == "static-llm":
        from .static_llm import StaticLlmBackend

        return StaticLlmBackend(task, track, reviewer_model=reviewer_model, private_dirs=private_dirs)
    if track.backend == "gpu":
        from .gpu import GpuBackend

        return GpuBackend(task, track)
    raise ValueError(f"unknown backend {track.backend!r} in {track.root}/track.yaml")
