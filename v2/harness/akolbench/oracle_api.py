"""The judge's view of a task's oracle.py.

An oracle module defines:

    TERMS: list[str]                      names of the spec's terms (term check)
    sample(rng, sizes, params=None) -> (inputs, params, dims)
        inputs  name -> ndarray (float64 / int64 / int32), fresh random data
        params  name -> int or float, passed to the kernel as scalars; when
                the caller passes `params`, the sampler keeps them and only
                draws new data (the repetitions of one timed call share them)
        dims    name -> int, derived sizes for the SOL formulas (e.g. nnz);
                array shapes must depend on `sizes` only
    reference(inputs, params, scale=None) -> name -> float64 ndarray
        `scale` maps a term name to a factor; the term check uses it.
    fixed_cells(inputs, params) -> name -> bool mask        (optional)
        cells the spec fixes; they must match the reference bit for bit.
    STATE_INPUTS: list[str]                                 (optional)
        names of the inputs that hold the state the steps advance (e.g. x0).
        `akol termcheck` perturbs them and requires the output at the timed
        size to move: if it does not, the early steps do not matter and a
        kernel could skip them.
    check(case, outputs) -> (ok: bool, details: dict)       (optional)
        the task's own correctness rule (a per-row bound, a per-cell
        order-aware tolerance, a chain rebuilt from the candidate's own
        outputs). When defined, the judge uses it instead of the rtol/atol
        rule of `compare` for every verdict (hidden cases, timed
        repetitions, scored regimes, the baseline's own checks); task.yaml's
        rtol/atol then only feed the measurement-only error profiles. The
        harness still fails a missing output, a wrong shape, a NaN or Inf
        and a fixed cell that is not bit-identical before calling it.
        `details` is recorded in result.json (`check_details`).
        Return contract, enforced: a bool (or numpy bool), or a 2-tuple
        whose first element is a bool (or numpy bool) and whose second is a
        dict or None. Anything else (a list, a dict, a number) raises
        InfrastructureError: a judge error, never a verdict.

Only judge-side code imports this module. It never runs in a candidate
process and is never copied to a workspace.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np

from .taskspec import Task


@dataclass
class Case:
    """One sampled problem instance and its reference answer."""

    sizes: dict[str, int]
    inputs: dict[str, np.ndarray]
    params: dict[str, Any]
    reference: dict[str, np.ndarray]
    fixed: dict[str, np.ndarray]
    variables: dict[str, float]  # sizes + dims, for the SOL formulas


# Why: load by path, under a private module name, so two tasks' oracles never
# collide and nothing needs to be on sys.path.
def load_oracle(task: Task) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"akol_oracle_{task.id}", task.oracle_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Why: hidden sizes are drawn here, in the judge, from the ranges in
# task.yaml; the agent only learns how many cases passed.
def draw_hidden_sizes(task: Task, rng: np.random.Generator) -> dict[str, int]:
    return {name: int(rng.integers(low, high + 1)) for name, (low, high) in task.hidden_ranges.items()}


# Why: small cases alone let a kernel keep a correct slow path for them and a
# wrong fast path for big inputs (a tile size that must divide the side, a
# thread split that drops a remainder). These cases are large and awkward:
# sizes named in `hidden_odd` are made odd.
def draw_large_hidden_sizes(task: Task, rng: np.random.Generator) -> dict[str, int]:
    sizes = {name: int(rng.integers(low, high + 1)) for name, (low, high) in task.hidden_large_ranges.items()}
    for name in task.hidden_odd:
        if name in sizes and sizes[name] % 2 == 0:
            low, high = task.hidden_large_ranges[name]
            sizes[name] += 1 if sizes[name] + 1 <= high else -1
    return sizes


# Why: one fixed timed size can be special-cased (and leaks through the
# reported time). The timed size is drawn per call from a declared range;
# baseline and candidate always get the same draw, so the speedup is
# unaffected, and a final batch shares one draw per task.
def draw_timed_sizes(task: Task, rng: np.random.Generator) -> dict[str, int]:
    sizes = dict(task.timed_sizes)
    for name, (low, high) in task.timed_ranges.items():
        sizes[name] = int(rng.integers(low, high + 1))
    return sizes


# Why: inputs and the reference are produced together so every caller checks
# against the answer for exactly the data it sent.
def make_case(
    oracle: ModuleType,
    rng: np.random.Generator,
    sizes: dict[str, int],
    *,
    params: dict[str, Any] | None = None,
    with_reference: bool = True,
) -> Case:
    inputs, params, dims = oracle.sample(rng, sizes, params)
    reference = oracle.reference(inputs, params) if with_reference else {}
    fixed = oracle.fixed_cells(inputs, params) if hasattr(oracle, "fixed_cells") else {}
    return Case(
        sizes=dict(sizes),
        inputs=inputs,
        params=params,
        reference=reference,
        fixed=fixed,
        variables={**{k: float(v) for k, v in sizes.items()}, **{k: float(v) for k, v in dims.items()}},
    )


# Why: one comparison rule for sessions, the final batch and the A/A test.
# NaN or Inf anywhere fails; fixed cells must be bit-identical (§4.5).
def compare(case: Case, outputs: dict[str, np.ndarray], rtol: float, atol: float) -> bool:
    for name, expected in case.reference.items():
        got = outputs.get(name)
        if got is None or got.shape != expected.shape or not np.all(np.isfinite(got)):
            return False
        if not np.allclose(got, expected, rtol=rtol, atol=atol):
            return False
        mask = case.fixed.get(name)
        if mask is not None and not fixed_cells_identical(got, expected, mask):
            return False
    return True


# Why: the spec fixes some cells bit for bit; a numeric comparison would
# accept -0.0 for +0.0 (and the recorded `fixed_cells_bit_identical` would
# then disagree with the verdict). Both are compared as 64-bit patterns.
def fixed_cells_identical(got: np.ndarray, expected: np.ndarray, mask: np.ndarray) -> bool:
    a = np.ascontiguousarray(np.asarray(got, dtype=np.float64)[mask])
    b = np.ascontiguousarray(np.asarray(expected, dtype=np.float64)[mask])
    return a.shape == b.shape and bool(np.array_equal(a.view(np.uint64), b.view(np.uint64)))


# Why: some tasks cannot state correctness as one rtol/atol per element (a
# bound for every input vector, a tolerance that depends on how many terms a
# cell sums). Their oracle defines `check`; every verdict of the judge goes
# through this one function, so the hidden cases, the timed repetitions, the
# scored regimes and the baseline's own checks cannot disagree. The generic
# guards (shape, finite, fixed cells bit-identical) apply to every task.
def verdict(oracle: ModuleType, case: Case, outputs: dict[str, np.ndarray], rtol: float, atol: float) -> tuple[bool, dict[str, Any] | None]:
    ok, details, _ = judge(oracle, case, outputs, rtol, atol)
    return ok, details


# The generic guards: (guard, details) of the first that fails, or None.
# `guard` is missing | shape | nonfinite | fixed_cells; `details` is what
# `verdict` reports (a missing output is reported as "shape", as before).
# Why (review Astra 4 Dec 3): each guard is checked over EVERY output before
# the next guard runs, so a structural or nonfinite fault in any output is
# reported even when another output also moved a fixed cell (termcheck
# treats fixed_cells as "not applicable", but a broken output as a failure).
def guard_failure(case: Case, outputs: dict[str, np.ndarray]) -> tuple[str, dict[str, Any]] | None:
    for name in case.reference:
        if outputs.get(name) is None:
            return "missing", {"error": "shape", "output": name}
    for name, expected in case.reference.items():
        if outputs[name].shape != expected.shape:
            return "shape", {"error": "shape", "output": name}
    for name in case.reference:
        if not np.all(np.isfinite(outputs[name])):
            return "nonfinite", {"error": "nonfinite", "output": name}
    for name, expected in case.reference.items():
        mask = case.fixed.get(name)
        if mask is not None and not fixed_cells_identical(outputs[name], expected, mask):
            return "fixed_cells", {"error": "fixed_cells", "output": name}
    return None


# Why (review Astra 4 Dec 2, #4): who decided is known from the control
# flow, never read back from the details (a hook may return any details,
# including {"error": "nonfinite"}). `stage`: "compare" (no hook: rtol/atol
# and the generic checks), "guard:<name>" (a generic guard rejected; the hook
# was not called), "hook_raised", or "hook" (the hook's own answer).
def judge(oracle: ModuleType, case: Case, outputs: dict[str, np.ndarray], rtol: float,
          atol: float) -> tuple[bool, dict[str, Any] | None, str]:
    hook = getattr(oracle, "check", None)
    if hook is None:
        return compare(case, outputs, rtol, atol), None, "compare"
    failed = guard_failure(case, outputs)
    if failed is not None:
        return False, failed[1], f"guard:{failed[0]}"
    # Why: the hook reads the candidate's own outputs (p5 rebuilds a chain
    # from them); finite but adversarial values can make it raise. That is a
    # wrong output, not a judge error (a judge error uses no cap, so it would
    # be a free evaluation). The caller treats a raise on the BASELINE's
    # output as an infrastructure error (details["error"] == "check_raised").
    try:
        found = hook(case, outputs)
    except Exception as error:  # noqa: BLE001 - any failure of the rule on this output
        return False, {"error": "check_raised", "type": type(error).__name__}, "hook_raised"
    ok, details = hook_result(found)
    return ok, plain(details), "hook"


# Why (review overnight 2): the result used to be read by truthiness, so a
# hook returning `[False, {...}]` (a list) or a details dict passed every
# output, the baseline's included, and nothing flagged it. Only a bool (or
# numpy bool), or a 2-tuple (bool, dict or None), is accepted; anything else
# is the oracle author's bug, raised as an infrastructure error (judge error,
# no cap used), never decided in either direction.
def hook_result(found: Any) -> tuple[bool, dict[str, Any]]:
    from .backends import InfrastructureError

    if isinstance(found, (bool, np.bool_)):
        return bool(found), {}
    if (isinstance(found, tuple) and len(found) == 2 and isinstance(found[0], (bool, np.bool_))
            and (found[1] is None or isinstance(found[1], dict))):
        return bool(found[0]), dict(found[1] or {})
    error = InfrastructureError(f"the oracle's check returned {type(found).__name__}"
                                + (f" of length {len(found)}" if isinstance(found, (tuple, list)) else "")
                                + "; the contract is a bool or a (bool, dict) tuple (an oracle bug)")
    error.hook_contract = True  # type: ignore[attr-defined]
    raise error


# Why (PROBLEM_SET section 4 item 5): on an exact-arithmetic family (every
# legal order gives the same bits) a run-to-run difference is a bug, so there
# determinism is part of correctness. An oracle marks such cases with an
# optional `exact_family(case) -> bool`; without it, a check hook's
# `details["exact_family"]` (p6-deposit's hook already reports it) is used.
def is_exact_family(oracle: ModuleType, case: Case, details: dict[str, Any] | None) -> bool:
    # A marker that raises is a judge-side bug: it propagates, and the backend
    # turns it into an infrastructure error (review Astra #6); before, it
    # silently switched the repeat off.
    marker = getattr(oracle, "exact_family", None)
    if callable(marker):
        return bool(marker(case))
    return bool((details or {}).get("exact_family"))


# JSON-safe copy of an oracle's details (numpy scalars and small arrays).
def plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist()) if value.size <= 64 else f"array{list(value.shape)}"
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return "inf" if value > 0 else ("-inf" if value < 0 else None)
    return value
