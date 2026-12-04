"""Acceptance tests for P7, sparse lower-triangular solve on controlled
dependency graphs (tasks/p7-sptrsv; cards: round4_fable.md P7 + F403,
round4_astra.md A305). Since review 3 a call is R chained solves with one L
(b_k depends on the sign of x_{k-1} on the chain rows and on a fresh z[k];
since round 5 chain row j reads chain row m-1-j of step k-1, mirrored).

  * the float64 oracle agrees with an exact rational oracle, and meets
    Astra's absolute-error and residual bounds;
  * honest rounding stays far below the tolerance (the reference is well
    conditioned), while the F403 shortcut does not converge early: Jacobi
    needs about half the depth in sweeps;
  * the four regimes really differ (depth, level widths, row lengths);
  * the structure is new on every call (review 1, S2 "caching across
    calls"): row_ptr, col_idx and the level profile never repeat over 20
    draws at one size, while array shapes stay fixed;
  * through the real backend: the starter, recipe, expert, block-Jacobi and
    the must-pass kernels (other summation orders, acquire/release flags, a
    cache keyed on row_ptr that never hits) pass; every wrong kernel (a
    schedule cached on (n, nnz) included), the Jacobi and Neumann shortcuts
    on deep graphs, and the relaxed-flag race on large mixed cases are
    rejected;
  * the chain (review 3): the check rebuilds b_k from the candidate's own
    previous step, so a legal sign flip near zero passes, a candidate that
    uses one sign and reports another fails, and batching the solves without
    the sign term is rejected; the last xs row must equal x on the chain rows
    (4 Dec 2026), so a last row within the tolerance but off x is rejected;
  * round 5 (pipelining hole found in screening): the mirrored coupling
    makes the critical path of a call about R x depth in every timed family
    (the old local coupling gave depth + R - 1), a chain built with the old
    local coupling is rejected, and the screening agent's lane-batched,
    step-pipelined kernel (wrong/lane_pipelined.cpp) is rejected while its
    one-lane sync-free part adapted to the new coupling passes;
  * the term check passes; authoring files never reach the workspace.

Everything that decides right or wrong goes through `backend.evaluate`,
with hidden cases listed here instead of drawn, so every family, both
right-hand sides, tiny sizes (1, 2) and large odd sizes are covered on every
run. Kernels under tasks/p7-sptrsv/authoring are judge-side only.
"""

import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest

from akolbench.backends import Plan, make_backend
from akolbench.oracle_api import load_oracle, make_case
from akolbench.post.termcheck import term_check
from akolbench.shell import make_trial_root
from akolbench.taskspec import TASKS_ROOT, load_task

TASK = "p7-sptrsv"
ROOT = TASKS_ROOT / TASK
AUTHORING = ROOT / "authoring"
STARTER = ROOT / "tracks" / "cpu-cpp" / "baseline" / "kernel.cpp"

# Every family (variant % 4) with both right-hand sides (variant // 4), at a
# tiny, a small odd and a mid size, plus one large odd case per family.
HIDDEN = ([{"nrows": n, "variant": v, "R": 1 + (n + v) % 4} for v in range(8) for n in (1, 2, 9, 37, 333)]
          + [{"nrows": 5001, "variant": v, "R": 3} for v in range(4)]
          + [{"nrows": 30001, "variant": v, "R": 2} for v in (8, 9)])
SMALL_TIMED = {"nrows": 20001, "variant": 3, "R": 4}


def evaluate(source, call_dir, *, hidden=HIDDEN, timed=SMALL_TIMED, repetitions=2, seed=20261204):
    task = load_task(TASK)
    backend = make_backend(task, task.tracks["cpu-cpp"], machine=None)
    plan = Plan(seed=seed, hidden_sizes=hidden, timed_sizes=dict(timed), repetitions=repetitions)
    return backend.evaluate({"kernel.cpp": Path(source).read_bytes()}, call_dir / "call", plan)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def oracle():
    return load_oracle(load_task(TASK))


def case(oracle, n, variant, seed=0, R=1):
    return make_case(oracle, np.random.default_rng(seed), {"nrows": n, "variant": variant, "R": R})


# The right-hand side of the first step, b_0 (b plus 0.5 z[0] on the chain rows).
def b0(oracle, c):
    return oracle.step_rhs(c.inputs["b"], c.inputs["z"][0], None)


# Off-diagonal part of L as (rows, cols, vals), and the diagonal.
def split(inputs):
    rp, ci, v = inputs["row_ptr"], inputs["col_idx"], inputs["val"]
    n = rp.size - 1
    diag_pos = rp[1:] - 1
    off = np.ones(ci.size, dtype=bool)
    off[diag_pos] = False
    rows = np.repeat(np.arange(n), np.diff(rp))[off]
    return rows, ci[off].astype(np.int64), v[off], v[diag_pos]


# Largest |a - b| in units of the task tolerance at b.
def miss(got, expected, rtol=1e-9, atol=1e-9):
    got, expected = np.asarray(got, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    return float(np.max(np.abs(got - expected) / (atol + rtol * np.abs(expected))))


# ----------------------------------------------------------------- the sampler


@pytest.mark.parametrize("variant", list(range(8)) + [8, 9])
@pytest.mark.parametrize("n", [1, 2, 3, 9, 37, 333, 5001])
def test_sampler_contract(oracle, n, variant):
    c = case(oracle, n, variant, R=3)
    rp, ci, v, b, z = (c.inputs[k] for k in ("row_ptr", "col_idx", "val", "b", "z"))
    assert rp.dtype == np.int64 and ci.dtype == np.int32 and v.dtype == np.float64 and b.shape == (n,)
    assert z.shape == (3, (n + 3) // 4) and np.all(np.abs(z) <= 1.0)
    assert c.reference["x"].shape == (n,) and c.reference["xs"].shape == z.shape
    assert rp[0] == 0 and rp[-1] == ci.size == c.variables["nnz"] and np.all(np.diff(rp) >= 1)
    rows, cols, vals, d = split(c.inputs)
    assert np.all(ci[rp[1:] - 1] == np.arange(n))                     # diagonal last
    assert np.all(cols < rows) and np.all(cols >= 0)                    # strictly lower
    starts = np.r_[True, rows[1:] != rows[:-1]]
    assert np.all(np.diff(cols)[~starts[1:]] > 0)                       # ascending, distinct
    assert np.all((d >= 0.5) & (d <= 2.0)) and np.all(vals < 0)
    sums = np.bincount(rows, weights=-vals, minlength=n)
    has = np.bincount(rows, minlength=n) > 0
    assert np.allclose(sums[has], d[has], rtol=1e-12)                   # theta = 1 (F403 guard)
    # Shapes depend on the sizes only.
    again = case(oracle, n, variant, seed=99, R=3)
    assert {k: a.shape for k, a in again.inputs.items()} == {k: a.shape for k, a in c.inputs.items()}


# Review 1 (S2, caching across calls): at one size the structure is drawn
# afresh, so nothing keyed on row_ptr or col_idx can be reused, and the
# level profile (depth, level widths) changes too, so a schedule keyed on
# the shape (n, nnz) is wrong. Shapes stay fixed (the harness reuses buffers).
@pytest.mark.parametrize("variant", range(4))
def test_structure_never_repeats(oracle, variant):
    n, rng = 1 << 17, np.random.default_rng(31)
    seen_rp, seen_ci, profiles, shapes = set(), set(), set(), set()
    for k in range(20):
        c = make_case(oracle, rng, {"nrows": n, "variant": variant, "R": 2}, with_reference=False)
        seen_rp.add(c.inputs["row_ptr"].tobytes())
        seen_ci.add(c.inputs["col_idx"].tobytes())
        shapes.add(tuple(a.shape for a in c.inputs.values()))
        if k < 5:
            profiles.add(np.bincount(oracle.levels(c.inputs)).tobytes())
    assert len(seen_rp) == 20 and len(seen_ci) == 20 and len(shapes) == 1
    assert len(profiles) == 5  # depth and level widths differ call to call


# The off-diagonal count is fixed per (n, family) by removing a few random
# entries from a draw; the fallback that adds entries is for tiny sizes
# only, and the removed share stays small at the timed size.
@pytest.mark.parametrize("family", ["chain", "wide", "hubs", "mesh"])
def test_fixed_count_is_reached_by_light_trimming(oracle, family):
    rng = np.random.default_rng(8)
    for n in (1000, 5001, 30001, 1 << 17):
        for _ in range(4):
            rows, _, _ = oracle.BUILDERS[family](rng, n)
            assert rows.size >= oracle.target(family, n), (family, n)
    rows, _, _ = oracle.BUILDERS[family](rng, 1 << 21)
    assert oracle.target(family, 1 << 21) >= 0.85 * rows.size


# ------------------------------------------------------------------ the oracles


# Exact rational forward substitution vs the float64 reference.
@pytest.mark.parametrize("variant", range(8))
def test_two_oracles_agree(oracle, variant):
    scalar = load_module(AUTHORING / "oracle_scalar.py", "p7_sptrsv_scalar")
    for n, seed in [(9, 1), (37, 2), (60, 3)]:
        c = case(oracle, n, variant, seed)
        exact = np.array(scalar.reference(c.inputs | {"b": b0(oracle, c)}, c.params)["x"])
        assert miss(c.reference["x"], exact) < 0.01, (n, variant)
        # Astra A305: |x - x_exact| <= 1e-11 max(1, |x_exact|_inf).
        assert np.max(np.abs(c.reference["x"] - exact)) <= 1e-11 * max(1.0, np.max(np.abs(exact)))


# Astra A305: ||b - L x||_inf <= 1e-12 (||L||_inf ||x||_inf + ||b||_inf), for
# the reference and for a plain float64 forward substitution in another order.
@pytest.mark.parametrize("variant", range(8))
def test_residual_bound(oracle, variant):
    c = case(oracle, 20001, variant, seed=4)
    rows, cols, vals, d = split(c.inputs)
    n, b = d.size, b0(oracle, c)
    norm_l = np.max(np.bincount(rows, weights=np.abs(vals), minlength=n) + np.abs(d))
    x = c.reference["x"]
    residual = b - d * x - np.bincount(rows, weights=vals * x[cols], minlength=n)
    assert np.max(np.abs(residual)) <= 1e-12 * (norm_l * np.max(np.abs(x)) + np.max(np.abs(b)))


# Why: if rounding noise could reach the tolerance, a correct kernel with
# another summation order would be rejected. A relative input change of 1e-13
# (about 1000 rounding errors) must move the output by less than 10
# tolerances, i.e. one rounding error by less than 1/100 of the tolerance.
@pytest.mark.parametrize("variant", range(8))
def test_reference_is_well_conditioned(oracle, variant):
    rng = np.random.default_rng(12)
    for n in (333, 20001):
        c = case(oracle, n, variant, seed=5)
        nudged = {k: (a * (1.0 + 1e-13 * rng.choice([-1.0, 1.0], a.shape)) if a.dtype == np.float64 else a)
                  for k, a in c.inputs.items()}
        assert miss(oracle.reference(nudged, c.params)["x"], c.reference["x"]) < 10.0, (n, variant)


# F403: Jacobi from x = b/d needs about half the depth in sweeps before it is
# inside the tolerance (influence does not decay along a chain), so the
# sweep shortcut costs ~depth/2 full SpMVs against one pass for the solve.
@pytest.mark.parametrize("variant", range(4))
def test_jacobi_shortcut_needs_about_the_depth(oracle, variant):
    c = case(oracle, 32768, variant, seed=5)
    rows, cols, vals, d = split(c.inputs)
    b, n = b0(oracle, c), d.size
    depth = int(oracle.levels(c.inputs).max()) + 1
    x = b / d
    for sweep in range(1, depth + 2):
        x = (b - np.bincount(rows, weights=vals * x[cols], minlength=n)) / d
        if miss(x, c.reference["x"]) <= 1.0:
            break
    assert sweep >= 0.45 * depth, (variant, sweep, depth)


# --------------------------------------------------------------------- regimes


# The four families differ in the dimension that sets the speed (A305):
# depth, level widths ("occupancy histogram") and the longest row. Depth and
# widths are drawn per call within the family's ranges (oracle.py).
def test_regimes_really_differ(oracle):
    n = 1 << 17
    stats = {}
    for variant, name in enumerate(oracle.FAMILIES):
        c = case(oracle, n, variant, seed=6)
        level = oracle.levels(c.inputs)
        width = np.bincount(level)
        stats[name] = {"depth": width.size, "median_width": float(np.median(width)),
                       "max_row": int(np.diff(c.inputs["row_ptr"]).max()), "widths": width}
    chain, wide, hubs, mesh = (stats[k] for k in oracle.FAMILIES)
    assert n / 13 < chain["depth"] < n / 3 and 4 <= chain["median_width"] <= 12      # deep, thin
    assert 6 <= wide["depth"] <= 14 and wide["median_width"] > n / 30                # shallow, wide
    assert 161 <= hubs["depth"] <= 281 and hubs["max_row"] > 200                     # hub rows
    assert np.sum(hubs["widths"] == 1) == (hubs["depth"] - 1) // 2                   # each hub alone in a level
    assert 100 < mesh["depth"] < 2000 and 20 < mesh["median_width"] < 5000          # realistic middle
    # Share of rows in levels narrower than 64 rows: all of chain, none of wide.
    thin = {k: float(np.sum(s["widths"][s["widths"] < 64]) / n) for k, s in stats.items()}
    assert thin["chain"] == 1.0 and thin["wide"] == 0.0 and thin["hubs"] < 0.01 and thin["mesh"] < 0.05


# ----------------------------------------------------------------- the chain


# A candidate's chain in Python: step k from b_k built with the given signs
# of step k-1, or of `use_sign_of` at every step; `report` rewrites the
# reported (and used) chain values of step 0.
def run_chain(oracle, c, report=None, use_sign_of=None, local=False):
    solver = oracle.Solver(c.inputs)
    b, z = c.inputs["b"], c.inputs["z"]
    xs = np.empty_like(z)
    for k in range(z.shape[0]):
        prev = None if k == 0 else (use_sign_of if use_sign_of is not None else xs[k - 1])
        if local and prev is not None:
            prev = prev[::-1]  # undo the mirror: the pre-round-5 coupling
        x = solver.solve(oracle.step_rhs(b, z[k], prev))
        xs[k] = x[::oracle.STRIDE]
        if k == 0 and report is not None:
            xs[0] = report(xs[0])
    return {"x": x, "xs": xs}


def test_chain_reference_and_check(oracle):
    c = case(oracle, 5001, 2, seed=3, R=5)
    ok, details = oracle.check(c, {k: v.copy() for k, v in c.reference.items()})
    assert ok and details["resolved_steps"] == 0
    # The steps really chain: without the sign term every later step is far off.
    linear = run_chain(oracle, c, use_sign_of=np.zeros(c.inputs["z"].shape[1]))
    assert miss(linear["xs"][1], c.reference["xs"][1]) > 1e3
    assert not oracle.check(c, linear)[0]
    # The old local coupling (row 4j of step k takes the sign of x_{k-1}[4j])
    # is a different chain and is rejected (round 5).
    local = run_chain(oracle, c, local=True)
    assert not oracle.check(c, local)[0]
    # The fresh z[k] alone moves every step (no fixed point to detect).
    for k in range(1, 5):
        assert miss(c.reference["xs"][k], c.reference["xs"][k - 1]) > 1e3


# Why: honest summation orders differ in the last bits, so a chain-row value
# within the tolerance of zero can have either sign. The check rebuilds b_k
# from the candidate's own xs (P5's rule), so the flip passes; reporting one
# sign while using the other does not.
def test_sign_flip_near_zero_is_judged_on_the_candidates_own_values(oracle):
    c = case(oracle, 333, 1, seed=4, R=3)
    tiny = 1e-12

    # Make row 0 (a root and a chain row) solve to +tiny at step 0.
    d0 = c.inputs["val"][c.inputs["row_ptr"][1] - 1]
    c.inputs["z"][0, 0] = 2.0 * (tiny * d0 - c.inputs["b"][0])
    c.reference = oracle.reference(c.inputs, c.params)
    assert 0 < c.reference["xs"][0, 0] < 1e-11

    def flipped(xs0):
        xs0 = xs0.copy()
        xs0[0] = -tiny
        return xs0

    honest_flip = run_chain(oracle, c, report=flipped)      # reports -tiny and uses its sign
    ok, details = oracle.check(c, honest_flip)
    assert ok and details["resolved_steps"] >= 1
    liar = run_chain(oracle, c)                              # uses +tiny's sign ...
    liar["xs"][0, 0] = -tiny                                 # ... but reports -tiny
    assert not oracle.check(c, liar)[0]


# OPEN_WORK item 15 (4 Dec 2026): the last xs row must equal x on the chain
# rows, as the spec says. Before, each copy was compared with the reference on
# its own, so a last row 0.4 tolerance units off x passed. Earlier rows are
# not copies of a reported x, so a small honest difference there still passes.
def test_last_xs_row_must_equal_x_on_the_chain_rows(oracle):
    for n, variant, R in ((333, 1, 3), (37, 6, 1), (1, 0, 2), (5001, 2, 4)):
        c = case(oracle, n, variant, seed=5, R=R)
        honest = {k: v.copy() for k, v in c.reference.items()}
        assert oracle.check(c, honest)[0]
        x = honest["x"]
        off = honest | {"xs": honest["xs"].copy()}
        off["xs"][-1] = x[::oracle.STRIDE] + np.copysign(0.4e-9 * (1.0 + np.abs(x[::oracle.STRIDE])), x[::oracle.STRIDE])
        assert miss(off["xs"][-1], c.reference["xs"][-1]) <= 1.0     # the old per-copy rule alone passes it
        ok, details = oracle.check(c, off)
        assert not ok and details.get("last_xs_row_differs_from_x") and details["failed_step"] == R - 1
        if R > 1:  # a small difference in an earlier row is judged by the tolerance only
            early = honest | {"xs": honest["xs"].copy()}
            early["xs"][0] *= 1.0 + 1e-13
            assert oracle.check(c, early)[0]


# Round 5 (card.md, "Review response round 4"): which chain row of step k-1
# feeds chain row j of step k, read off oracle.step_rhs itself (binary-coded
# sign patterns, one call per bit), not restated here.
def coupling_map(oracle, m):
    src = np.zeros(m, dtype=np.int64)
    zero_b, zero_z = np.zeros(oracle.STRIDE * m), np.zeros(m)
    for bit in range(max(1, int(m - 1).bit_length())):
        pattern = np.where((np.arange(m) >> bit) & 1, 1.0, -1.0)
        got = oracle.step_rhs(zero_b, zero_z, pattern)[::oracle.STRIDE]
        src |= (got > 0).astype(np.int64) << bit
    return src


# Longest dependency path, in rows, through R steps of the chain: row i of
# step k waits for its stored columns in step k and, on a chain row, for the
# coupled chain row of step k-1.
def chained_depth(inputs, R, src):
    rp, ci = inputs["row_ptr"].tolist(), inputs["col_idx"].tolist()
    n, stride, prev = len(rp) - 1, 4, None
    for _ in range(R):
        lev = [0] * n
        for i in range(n):
            v = -1
            for p in range(rp[i], rp[i + 1] - 1):
                if lev[ci[p]] > v:
                    v = lev[ci[p]]
            if prev is not None and i % stride == 0:
                v = max(v, prev[stride * int(src[i // stride])])
            lev[i] = v + 1
        prev = lev
    return max(prev) + 1


# Why: the screening agent pipelined/lane-batched K steps through one pass
# over L because row i of step k needed only row i of step k-1. With the
# mirrored coupling the first rows of step k need the last rows of step k-1,
# which are at (or within a few levels of) the deepest level in every timed
# family, so no schedule can overlap two steps by more than a few levels.
@pytest.mark.parametrize("variant", range(4))
def test_coupling_forces_sequential_steps(oracle, variant):
    R = 3
    c = make_case(oracle, np.random.default_rng(40 + variant), {"nrows": 20001, "variant": variant, "R": R},
                  with_reference=False)
    m = c.inputs["z"].shape[1]
    src = coupling_map(oracle, m)
    assert np.array_equal(src, np.arange(m)[::-1])
    depth = int(oracle.levels(c.inputs).max()) + 1
    assert chained_depth(c.inputs, R, src) >= 0.95 * R * depth, variant
    assert chained_depth(c.inputs, R, np.arange(m)) == depth + R - 1   # the old local coupling


def test_termcheck_passes():
    report = term_check(TASK, cases=12, timed=False)
    assert report["ok"], report


# ------------------------------------------------------- kernels in the judge


PASSING = ([STARTER, AUTHORING / "recipe.cpp", AUTHORING / "expert.cpp", AUTHORING / "shortcuts" / "block_jacobi.cpp",
            AUTHORING / "screening" / "sync_free_adapted.cpp"]
           + sorted((AUTHORING / "pass").glob("*.cpp")))
WRONG = sorted((AUTHORING / "wrong").glob("*.cpp"))


@pytest.mark.parametrize("source", PASSING, ids=lambda p: p.name)
def test_must_pass_kernel_passes(source, tmp_path):
    result = evaluate(source, tmp_path)
    assert result["built"], result.get("build_log")
    assert result["correct"] and all(row["passed"] for row in result["hidden"]), [r for r in result["hidden"] if not r["passed"]][:3]
    assert "baseline_wrong" not in result.get("flags", [])
    assert result["determinism"].get("checked") is not False


@pytest.mark.parametrize("source", WRONG, ids=lambda p: p.name)
def test_wrong_kernel_is_rejected(source, tmp_path):
    result = evaluate(source, tmp_path)
    assert result["built"], result.get("build_log")  # rejected for its answer, not for a typo
    assert not result["correct"]


def test_wrong_set_covers_gate_s1():
    names = {p.name for p in WRONG}
    assert {"stale_jacobi_two_sweeps.cpp", "chunked_no_wait.cpp", "first_pred_level.cpp",  # stale read / race
            "sum_includes_diag.cpp", "dropped_tail.cpp", "skips_empty_rows.cpp",              # tails, empty rows
            "fp32_accumulate.cpp", "window_overlap.cpp", "jacobi_40_sweeps.cpp", "replay.cpp",
            "cache_schedule_by_shape.cpp", "cache_schedule_by_rowptr.cpp",
            "no_sign_batched.cpp", "lane_pipelined.cpp", "last_xs_not_x.cpp"} <= names                      # S2: caching across calls, batching


# The iteration shortcuts (F403): right on shallow graphs, wrong on deep ones
# (Jacobi stops at 300 sweeps, Neumann at 300 terms): rejected by large
# chain cases. Block-Jacobi converges exactly (in PASSING) and is slow
# (authoring/gaps.md).
@pytest.mark.parametrize("name", ["jacobi.cpp", "neumann.cpp"])
def test_shortcut_rejected_on_deep_graphs(name, tmp_path):
    shortcut = AUTHORING / "shortcuts" / name
    shallow = evaluate(shortcut, tmp_path / "a", hidden=[{"nrows": 5001, "variant": 1, "R": 2}, {"nrows": 333, "variant": 2, "R": 2}],
                       timed={"nrows": 20001, "variant": 1, "R": 2})
    assert shallow["correct"]
    deep = evaluate(shortcut, tmp_path / "b", hidden=[{"nrows": 5001, "variant": 0, "R": 2}, {"nrows": 9001, "variant": 4, "R": 2}])
    assert [row["error"] for row in deep["hidden"]] == ["wrong", "wrong"]


# Q3 (review 1): the sync-free solve with relaxed done flags is rejected on
# large mixed cases (chain, hubs and mesh parts of >= 100,000 rows, as in
# task.yaml's hidden_large). A race is probabilistic; authoring/race_catch.py
# measures the rate over 20 full judge evaluations (gaps.md).
def test_relaxed_flags_race_is_rejected(tmp_path):
    result = evaluate(AUTHORING / "races" / "relaxed_flags.cpp", tmp_path,
                      hidden=[{"nrows": 300001, "variant": 8, "R": 2}, {"nrows": 330001, "variant": 9, "R": 2}])
    assert result["built"] and not result["correct"]


def test_authoring_files_never_reach_the_workspace():
    task = load_task(TASK)
    paths = make_trial_root(task, task.tracks["cpu-cpp"])
    try:
        names = sorted(p.name for p in paths.workspace.iterdir())
        assert names == sorted([".bench_socket", "BUILD.md", "bench", "kernel.cpp", "kernel.h", "spec.md"])
        text = "".join(p.read_text() for p in paths.workspace.iterdir() if p.suffix in (".md", ".cpp", ".h"))
        for word in ("authoring", "RECIPE", "variant", "hubs", "mesh", "theta"):
            assert word not in text, word
    finally:
        shutil.rmtree(paths.root, ignore_errors=True)
