"""`akol termcheck` judges "the output moved" with the task's own rule (OPEN_WORK item 8).

For an oracle with a `check` hook (P5, P6, P7, spmv), a perturbed reference is
"detected" only if the hook rejects it; without a hook, rtol/atol decides as
before. The hooks here are stand-ins that disagree with rtol/atol on purpose.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

import akolbench.post.termcheck as termcheck
from akolbench.oracle_api import load_oracle
from akolbench.post.termcheck import term_check


def with_hook(real, hook):
    """The real oracle with its `check` replaced (hook=None removes it)."""
    fields = {k: getattr(real, k) for k in dir(real) if not k.startswith("__") and k != "check"}
    if hook is not None:
        fields["check"] = hook
    return types.SimpleNamespace(**fields)


@pytest.fixture
def swap_hook(monkeypatch):
    def install(hook):
        monkeypatch.setattr(termcheck, "load_oracle", lambda task: with_hook(load_oracle(task), hook))
    return install


def test_a_task_without_a_hook_still_uses_rtol_atol(tasks_root):
    report = term_check("gs3d", tasks_root=tasks_root, cases=2, timed=False)
    assert report["rule"] == "rtol/atol" and report["ok"]
    assert all(t["cases_detected"] == 2 and t["check_raised"] == 0 for t in report["terms"].values())
    assert report["hook_negative_control"]["checked"] is False


def test_the_real_hook_is_used_and_passes(tasks_root):
    report = term_check("spmv", tasks_root=tasks_root, cases=2, timed=False)
    assert report["rule"] == "check hook" and report["ok"]


def test_a_hook_that_accepts_the_moved_output_means_the_term_is_not_detected(tasks_root, swap_hook):
    # rtol/atol would see the 1% change; a rule that accepts it says the term does not matter, so the term fails.
    swap_hook(lambda case, outputs: (True, {}))
    report = term_check("spmv", tasks_root=tasks_root, cases=2, timed=False)
    assert report["rule"] == "check hook" and not report["ok"]
    assert all(t["cases_detected"] == 0 for t in report["terms"].values())


def test_a_strict_hook_detects_a_change_inside_rtol_atol(tasks_root, swap_hook):
    factor = 1.0 + 1e-13  # far inside spmv's rtol/atol
    swap_hook(None)
    plain = term_check("spmv", tasks_root=tasks_root, cases=2, factor=factor, timed=False)
    assert plain["rule"] == "rtol/atol" and not plain["ok"]

    def bitwise(case, outputs):
        return bool(all(np.array_equal(outputs[n], r) for n, r in case.reference.items())), {}

    swap_hook(bitwise)
    strict = term_check("spmv", tasks_root=tasks_root, cases=2, factor=factor, timed=False)
    assert strict["rule"] == "check hook"
    assert all(t["cases_detected"] == 2 for t in strict["terms"].values())


def test_a_raising_hook_is_reported_and_does_not_count_as_detection(tasks_root, swap_hook):
    def raises(case, outputs):
        raise ValueError("broken rule")

    swap_hook(raises)
    report = term_check("spmv", tasks_root=tasks_root, cases=2, timed=False)
    assert not report["ok"]
    assert all(t["cases_detected"] == 0 and t["check_raised"] == 2 for t in report["terms"].values())


def test_the_step_check_uses_the_hook_too(tasks_root, swap_hook):
    swap_hook(lambda case, outputs: (True, {}))  # accepts anything: no step count can be told apart
    steps = term_check("spmv", tasks_root=tasks_root, cases=1)["steps"]
    assert steps["checked"] and steps["rule"] == "check hook" and not steps["ok"]
    assert not any(row["differs"] for row in steps["fewer_steps"].values())


def test_a_guard_rejection_is_not_counted_as_the_hooks(swap_hook):
    # Review Astra 4 Dec, #1: on P6 with seed 4 the one sampled case is exact-family
    # (every cell fixed), so the fixed-cell guard rejects both scaled references
    # before the hook runs. An accept-all hook must not be credited with that,
    # and the report must not pass on guard rejections alone.
    swap_hook(lambda case, outputs: (True, {}))
    report = term_check("p6-deposit", cases=1, seed=4, timed=False)  # the real task.yaml
    assert report["rule"] == "check hook" and not report["ok"]
    for t in report["terms"].values():
        assert t["cases_detected"] == 0 and not t["ok"]
        assert t["guard_rejected"] == 1 and t["guard_rejections"] == {"fixed_cells": 1}
    # The negative control had no case where the hook decides: that is not a pass either.
    control = report["hook_negative_control"]
    assert control["applicable"] == 0 and not control["ok"]


def test_the_real_p6_hook_on_the_guarded_case_is_reported_but_not_credited():
    report = term_check("p6-deposit", cases=1, seed=4, timed=False)  # the real task.yaml
    assert all(t["cases_detected"] == 0 and t["guard_rejected"] == 1 and not t["ok"] for t in report["terms"].values())
    assert not report["ok"]


# ---- review Astra 4 Dec 2: malformed perturbations, stage from control flow, finite control

def bitwise(case, outputs):
    return bool(all(np.array_equal(outputs[n], r) for n, r in case.reference.items())), {}


@pytest.fixture
def swap_oracle(monkeypatch):
    """The real oracle with its `check` and/or `reference` replaced."""
    def install(hook, reference=None):
        def load(task):
            real = load_oracle(task)
            fake = with_hook(real, hook)
            if reference is not None:
                fake.reference = reference(real.reference)
            return fake
        monkeypatch.setattr(termcheck, "load_oracle", load)
    return install


def every_second_scaled(edit):
    """A reference wrapper that applies `edit` to every second scaled reference (case 2 of 2)."""
    calls = {"n": 0}

    def wrap(real):
        def reference(inputs, params, scale=None, **kw):
            out = real(inputs, params, scale=scale, **kw) if scale is not None else real(inputs, params, **kw)
            if scale is not None:
                calls["n"] += 1
                if calls["n"] % 2 == 0:
                    out = edit(dict(out))
            return out
        return reference
    return wrap


def test_a_nonfinite_perturbation_fails_the_term_even_if_another_case_is_detected(tasks_root, swap_oracle):
    swap_oracle(bitwise, every_second_scaled(lambda out: {n: np.full_like(v, np.nan) for n, v in out.items()}))
    report = term_check("spmv", tasks_root=tasks_root, cases=2, timed=False)
    assert not report["ok"]
    for t in report["terms"].values():
        assert t["cases_detected"] == 1 and t["guard_rejections"] == {"nonfinite": 1} and not t["ok"]


@pytest.mark.parametrize("edit, guard", [
    (lambda out: {n: v[:-1] for n, v in out.items()}, "shape"),
    (lambda out: {}, "missing"),
])
def test_a_wrong_shape_or_missing_output_is_reported_not_raised(tasks_root, swap_oracle, edit, guard):
    swap_oracle(bitwise, every_second_scaled(edit))
    report = term_check("spmv", tasks_root=tasks_root, cases=2, timed=False)
    assert not report["ok"]
    assert all(t["guard_rejections"] == {guard: 1} and not t["ok"] for t in report["terms"].values())


def test_a_hook_rejection_is_the_hooks_whatever_its_details_say(tasks_root, swap_hook):
    # Finite, right-shaped arrays: the generic guards pass, so the hook decided.
    swap_hook(lambda case, outputs: (False, {"error": "nonfinite"}))
    report = term_check("spmv", tasks_root=tasks_root, cases=2, timed=False)
    assert all(t["cases_detected"] == 2 and t["guard_rejected"] == 0 and t["ok"] for t in report["terms"].values())


def test_the_negative_control_stays_finite_and_credits_only_the_hook():
    case = types.SimpleNamespace(reference={"y": np.array([1.6e308, -1.6e308, 0.0, 2.0])}, fixed={})
    task = types.SimpleNamespace(rtol=1e-12, atol=0.0)
    seen = []

    def accept_all(case, outputs):
        seen.append(outputs["y"])
        return True, {}

    report = termcheck.hook_control(task, types.SimpleNamespace(check=accept_all), [case])
    assert len(seen) == 2 and np.all(np.isfinite(seen[1])) and not np.array_equal(seen[1], case.reference["y"])
    assert report["applicable"] == 1 and report["rejected"] == 0 and report["guard_rejections"] == {} and not report["ok"]
    strict = termcheck.hook_control(task, types.SimpleNamespace(check=bitwise), [case])
    assert strict["rejected"] == 1 and strict["ok"]


# ---- review Astra 4 Dec 3: several outputs; a fixed-cell change must not hide a broken one

def two_output_case():
    reference = {"a": np.array([1.0, 2.0, 3.0]), "b": np.array([4.0, 5.0, 6.0])}
    return types.SimpleNamespace(reference=reference, fixed={"a": np.array([True, False, False])})


TWO_OUTPUT_TASK = types.SimpleNamespace(rtol=1e-12, atol=0.0)
WITH_HOOK = types.SimpleNamespace(check=bitwise)
NO_HOOK = types.SimpleNamespace()


@pytest.mark.parametrize("oracle", [WITH_HOOK, NO_HOOK], ids=["hook", "no-hook"])
def test_nan_in_one_output_is_reported_although_another_moved_a_fixed_cell(oracle):
    case = two_output_case()
    other = {"a": np.array([1.5, 2.0, 3.0]), "b": np.array([4.0, np.nan, 6.0])}
    outcome, largest = termcheck._judge(TWO_OUTPUT_TASK, case, other, oracle)
    assert outcome == "guard:nonfinite" and largest == 0.5  # a broken perturbation: the term fails (BROKEN)
    assert "nonfinite" in termcheck.BROKEN


@pytest.mark.parametrize("oracle", [WITH_HOOK, NO_HOOK], ids=["hook", "no-hook"])
def test_a_missing_or_misshapen_second_output_is_reported_not_raised(oracle):
    case = two_output_case()
    fixed_moved_b_absent = {"a": np.array([1.5, 2.0, 3.0])}
    assert termcheck._judge(TWO_OUTPUT_TASK, case, fixed_moved_b_absent, oracle) == ("guard:missing", 0.0)
    nan_a_short_b = {"a": np.array([1.0, np.nan, 3.0]), "b": np.array([4.0, 5.0])}
    assert termcheck._judge(TWO_OUTPUT_TASK, case, nan_a_short_b, oracle) == ("guard:shape", 0.0)


def test_guards_run_in_order_over_every_output():
    from akolbench.oracle_api import guard_failure

    case = two_output_case()
    assert guard_failure(case, {"a": np.array([1.5, 2.0, 3.0]), "b": np.array([4.0, np.nan, 6.0])})[0] == "nonfinite"
    assert guard_failure(case, {"a": np.array([np.nan, 2.0, 3.0]), "b": np.array([4.0])})[0] == "shape"
    assert guard_failure(case, {"a": np.array([1.0, 2.0])})[0] == "missing"
    assert guard_failure(case, {"a": np.array([1.5, 2.0, 3.0]), "b": np.array([4.0, 5.0, 6.0])})[0] == "fixed_cells"
    assert guard_failure(case, dict(case.reference)) is None
