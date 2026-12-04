"""`akol termcheck`: does every term, and every step, of the specification matter? (§4.3)

Terms. For each term the oracle names, the reference is recomputed with that
term scaled by a factor (default 1.01). On every sampled case the output must
then differ from the unperturbed reference by more than the task's tolerance.
A term that fails could be dropped by a candidate without the judge noticing;
the design says such a term is removed from the task.

Steps, at the TIMED size (the hidden cases are too short to show it). If the
iteration settles, a kernel can stop early or start late and still match the
oracle. Two checks, both on the reference:

  * fewer steps: the output after N steps must differ beyond tolerance from
    the output after N-1, N-2 and N/2 steps (no fixed point, no 2-cycle);
  * the start still matters: with the state inputs (oracle.STATE_INPUTS)
    perturbed by 1e-6 relative, the output after N steps must differ beyond
    tolerance (otherwise the first steps are forgotten and can be skipped).

The rule. "Differs" means: the task's own correctness rule rejects the
other output as an answer to the case. For an oracle with a `check` hook
(P5, P6, P7) that is the hook, called through `oracle_api.judge` (which
`verdict` wraps) exactly as the judge calls it (the case's own reference,
the other output as the candidate's);
only an explicit rejection BY THE HOOK counts. A hook that raises is reported
apart (`check_raised`) and counts as not detected. The generic guards run
first, by termcheck itself (`oracle_api.judge` reports which stage decided,
from the control flow, never from the hook's details), and each guard
rejection is counted by name under `guard_rejections`:

  * fixed_cells: the scaled term moved a cell the spec fixes (on P6's exact
    family every cell is fixed). Expected, and not evidence either way about
    the hook: the case is NOT APPLICABLE and leaves the denominator.
  * missing, shape, nonfinite: the scaled reference itself is broken (an
    output absent or of the wrong shape, NaN or Inf). The perturbation is
    malformed, so the term FAILS, whatever the other cases show
    (review Astra 4 Dec 2, #2).

A term passes when it has no broken perturbation, the hook rejected it on
every applicable case, and there is at least one applicable case: a term
rejected only by guards is reported as not detected and fails (review Astra
4 Dec, #1). For a task without a hook, missing, shape and nonfinite are
failures in the same way; otherwise rtol/atol decides as before.
`max_abs_change` is the largest finite absolute change, for information
(0 when an output is missing or of the wrong shape).

Hook controls: for an oracle with a `check` hook, on every sampled case the
hook must accept the reference itself and explicitly reject (return False,
not raise) a clearly wrong output (`hook_control`); a sample where no case
reaches the hook (every cell fixed) does not pass.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..oracle_api import draw_hidden_sizes, guard_failure, judge, load_oracle, make_case
from ..taskspec import Task, load_task

STATE_PERTURBATION = 1e-6


def rule_name(oracle: Any) -> str:
    return "check hook" if getattr(oracle, "check", None) is not None else "rtol/atol"


# Why (OPEN_WORK item 8): P5 and P6 are judged by their `check` hook, not by
# rtol/atol (P5's tolerance is a per-row bound on the stored matrix, P6's a
# per-cell budget, bit-exact on the exact family). A term whose effect stays
# inside rtol/atol but outside the hook's rule (or the reverse) was misjudged.
# The question asked is the judge's: would this output be rejected?
# Why (review Astra 4 Dec, #1, and 4 Dec 2, #3/#4): the generic guards run
# BEFORE anything reads the arrays (a missing or wrong-shaped output used to
# raise KeyError/ValueError here), and who rejected comes from the stage
# `judge` returns, not from the hook's details. The outcome is one of:
# "rejected" (by the hook, or by rtol/atol for a task without one),
# "accepted", "check_raised", or "guard:<name>" (missing, shape, nonfinite,
# fixed_cells; the hook was not called).
def _judge(task: Task, case: Any, other: dict[str, np.ndarray], oracle: Any = None) -> tuple[str, float]:
    """(outcome, largest finite absolute change)."""
    other = {name: np.asarray(v) for name, v in other.items()}
    failed = guard_failure(case, other)
    largest = 0.0
    # Subtract only when every output is present with the reference's shape
    # (guard_failure checks presence, then shape, over all outputs first).
    if all(other.get(name) is not None and other[name].shape == expected.shape
           for name, expected in case.reference.items()):
        for name, expected in case.reference.items():
            with np.errstate(invalid="ignore", over="ignore"):
                change = np.abs(other[name] - expected)
            change = change[np.isfinite(change)]
            largest = max(largest, float(change.max()) if change.size else 0.0)
    if oracle is not None and getattr(oracle, "check", None) is not None:
        ok, _, stage = judge(oracle, case, other, task.rtol, task.atol)
        if stage.startswith("guard:"):
            return stage, largest
        if stage == "hook_raised":
            return "check_raised", largest
        return ("accepted" if ok else "rejected"), largest
    # Without a hook: a broken output is a broken perturbation; fixed cells are
    # left to rtol/atol, as before.
    if failed is not None and failed[0] in BROKEN:
        return f"guard:{failed[0]}", largest
    differs = any(not np.allclose(other[name], expected, rtol=task.rtol, atol=task.atol)
                  for name, expected in case.reference.items())
    return ("rejected" if differs else "accepted"), largest


# Guards that mean the perturbed reference itself is malformed (the term fails);
# a fixed_cells rejection only makes the case not applicable.
BROKEN = ("missing", "shape", "nonfinite")


def _step_row(outcome: str, largest: float) -> dict[str, Any]:
    row: dict[str, Any] = {"differs": outcome == "rejected", "max_abs_change": largest}
    if outcome == "check_raised":
        row["check_raised"] = True
    if outcome.startswith("guard:"):
        row["guard_rejected"] = outcome.split(":", 1)[1]
    return row


# Why: the timed size is where a settled iteration pays off, so that is the
# size checked: the nominal one, with the largest step count the judge can draw.
def step_check(task: Task, oracle: Any, rng: np.random.Generator) -> dict[str, Any]:
    name = getattr(oracle, "STEPS_PARAM", "steps")
    sizes = dict(task.timed_sizes)
    if name in task.timed_ranges:
        sizes[name] = int(task.timed_ranges[name][1])
    case = make_case(oracle, rng, sizes)
    total = case.params.get(name)
    if not isinstance(total, (int, np.integer)) or total < 2:
        return {"checked": False, "ok": True, "reason": f"the oracle's params have no integer {name!r} of at least 2"}
    fewer = {}
    for count in sorted({total - 1, total - 2, total // 2} - {0, total}):
        fewer[str(count)] = _step_row(*_judge(task, case, oracle.reference(case.inputs, case.params | {name: int(count)}), oracle))
    report: dict[str, Any] = {"checked": True, "rule": rule_name(oracle), "sizes": sizes, "steps": int(total), "fewer_steps": fewer}
    state = [n for n in getattr(oracle, "STATE_INPUTS", []) if n in case.inputs]
    if state:
        inputs = dict(case.inputs)
        for n in state:
            inputs[n] = case.inputs[n] * (1.0 + STATE_PERTURBATION * rng.standard_normal(case.inputs[n].shape))
        report["start_matters"] = {"inputs": state} | _step_row(*_judge(task, case, oracle.reference(inputs, case.params), oracle))
    else:
        report["start_matters"] = None  # the oracle declares no STATE_INPUTS
    report["ok"] = all(row["differs"] for row in fewer.values()) and (report["start_matters"] is None or report["start_matters"]["differs"])
    return report


def term_check(task_id: str, *, tasks_root: Path | None = None, cases: int = 5, factor: float = 1.01, seed: int = 0,
               timed: bool = True) -> dict[str, Any]:
    task = load_task(task_id, tasks_root)
    oracle = load_oracle(task)
    rng = np.random.default_rng(seed)
    sampled = [make_case(oracle, rng, draw_hidden_sizes(task, rng)) for _ in range(cases)]
    terms = {}
    for term in oracle.TERMS:
        detected, largest, raised, guards = 0, 0.0, 0, {}
        for case in sampled:
            outcome, change = _judge(task, case, oracle.reference(case.inputs, case.params, scale={term: factor}), oracle)
            largest = max(largest, change)
            detected += outcome == "rejected"
            raised += outcome == "check_raised"
            if outcome.startswith("guard:"):
                guard = outcome.split(":", 1)[1]
                guards[guard] = guards.get(guard, 0) + 1
        guard_rejected = sum(guards.values())
        broken = sum(guards.get(g, 0) for g in BROKEN)
        applicable = cases - guards.get("fixed_cells", 0)
        # cases_detected counts the hook's own rejections only. A fixed_cells
        # rejection makes the case not applicable; a broken perturbation fails
        # the term; at least one applicable case is needed.
        terms[term] = {"cases_detected": detected, "cases": cases, "applicable": applicable,
                       "max_abs_change": largest, "check_raised": raised,
                       "guard_rejected": guard_rejected, "guard_rejections": guards,
                       "ok": broken == 0 and applicable >= 1 and detected == applicable}
    steps = step_check(task, oracle, rng) if timed else {"checked": False, "ok": True, "reason": "skipped (timed=False)"}
    control = hook_control(task, oracle, sampled)
    return {"task": task_id, "factor": factor, "rule": rule_name(oracle), "terms": terms, "steps": steps,
            "hook_negative_control": control,
            "ok": all(t["ok"] for t in terms.values()) and steps["ok"] and control["ok"]}


# Why (review overnight 2): a `check` hook that accepts everything (a wrong
# return type read as true, a rule that never fails) passes every output and
# the baseline too, so nothing in a session would flag it. On every sampled
# case the hook gets a clearly wrong output: the reference moved by half its
# magnitude plus one, finite, with the spec's fixed cells left exact so the
# generic guards do not decide first. It must reject it. The hook's return
# contract is enforced by `verdict` (a contract violation raises).
# Why (review Astra 2, #5): a rejection counts only if the hook returned
# False; a hook that raised (`verdict` reports `check_raised`) has not
# rejected anything, and a hook that raises on everything would otherwise
# pass. The hook must also ACCEPT the unmodified reference on every case
# (a hook that rejects everything is as broken as one that accepts all).
# Why (review Astra 4 Dec 2, #5): only the hook's own rejection counts
# (stage from `judge`, not the details), and the wrong output must stay
# finite: x + (0.5 |x| + 1) overflows for |x| near the float64 maximum, and
# the nonfinite guard then rejected it in the hook's place. Where it would
# overflow the cell moves the other way, x - (0.5 |x| + 1), the same distance.
def wrong_output(expected: np.ndarray) -> np.ndarray:
    step = 0.5 * np.abs(expected) + 1.0
    with np.errstate(over="ignore"):  # both sides are computed for every cell; the finite one is kept
        up, down = expected + step, expected - step
    return np.where(np.isfinite(up), up, down)


def hook_control(task: Task, oracle: Any, cases: list[Any]) -> dict[str, Any]:
    if getattr(oracle, "check", None) is None:
        return {"checked": False, "ok": True, "reason": "the oracle has no check hook (rtol/atol rule)"}
    rejected, applicable, accepted, raised, guarded = 0, 0, 0, 0, {}
    for case in cases:
        valid = {name: np.array(expected, copy=True) for name, expected in case.reference.items()}
        ok, _, stage = judge(oracle, case, valid, task.rtol, task.atol)
        accepted += bool(ok) and stage == "hook"
        raised += stage == "hook_raised"
        wrong, moved_cells = {}, 0
        for name, expected in case.reference.items():
            moved = wrong_output(expected)
            mask = case.fixed.get(name)
            wrong[name] = np.where(mask, expected, moved) if mask is not None else moved
            moved_cells += int(expected.size - (np.count_nonzero(mask) if mask is not None else 0))
        if moved_cells == 0:  # every cell is fixed (p6's exact family): the generic bitwise guard decides, not the hook
            continue
        applicable += 1
        ok, _, stage = judge(oracle, case, wrong, task.rtol, task.atol)
        if stage == "hook_raised":
            raised += 1
        elif stage.startswith("guard:"):  # not the hook's rejection: the control fails
            guarded[stage[6:]] = guarded.get(stage[6:], 0) + 1
        elif not ok:
            rejected += 1
    return {"checked": True, "cases": len(cases), "applicable": applicable, "rejected": rejected,
            "accepted_valid": accepted, "check_raised": raised, "guard_rejections": guarded,
            # Why (review Astra 4 Dec, #1): with no applicable case (every sampled
            # case all-fixed) the hook was never shown a wrong output to reject.
            "ok": applicable >= 1 and rejected == applicable and accepted == len(cases) and raised == 0,
            "valid_output": "the reference itself",
            "wrong_output": "reference + (0.5 |reference| + 1), or minus where plus would overflow (fixed cells exact)"}
