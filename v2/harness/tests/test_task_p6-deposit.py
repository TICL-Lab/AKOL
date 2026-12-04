"""Acceptance tests for P6, charge deposition with clustered particles
(tasks/p6-deposit; cards: Fable P6, Astra A311).

Through the real judge path (`backend.evaluate`, hidden cases listed here so
all four regimes, both value families, extents of 2, one particle and large
odd meshes are covered on every run):
  the starter, the expert, the recipe, the shortcut and every must-pass
  kernel (other summation orders) pass; every wrong kernel is rejected
  (gate S1), the racy one included.
In process (authoring/kernels.py), at the timed size, which the judge path
here does not reach (the judge applies the same rule through oracle.check):
  the card's per-cell rule |d_c| <= 2e-14 + (m_c+16) 2^-52 S_c holds for every
  passing kernel and fails for every wrong one, on every regime at the
  timed size; the exact family is bit-exact for every passing kernel.
Oracles: oracle.py against the exact rational oracle_scalar.py. Regimes:
they really differ (occupancy, hot cells, order). The cell cap holds.
"""

import importlib.util
import shutil
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from akolbench.backends import Plan, make_backend
from akolbench.oracle_api import load_oracle, make_case
from akolbench.post.termcheck import term_check
from akolbench.shell import make_trial_root
from akolbench.taskspec import TASKS_ROOT, load_task

TASK = "p6-deposit"
ROOT = TASKS_ROOT / TASK
AUTHORING = ROOT / "authoring"
STARTER = ROOT / "tracks" / "cpu-cpp" / "baseline" / "kernel.cpp"
sys.path.insert(0, str(AUTHORING))
import kernels  # noqa: E402

# Small odd and prime extents, every variant (0-3 regimes, 4-7 exact family),
# then the awkward ones: extents of 2, one particle, a large odd mesh with
# enough particles for threads to overlap, in both families.
HIDDEN = (
    [{"nx": 13, "ny": 7, "nz": 11, "npart": 3001, "variant": v} for v in range(8)]
    + [
        {"nx": 2, "ny": 2, "nz": 2, "npart": 517, "variant": 2},
        {"nx": 2, "ny": 29, "nz": 3, "npart": 1, "variant": 4},
        {"nx": 29, "ny": 2, "nz": 17, "npart": 2999, "variant": 7},
        {"nx": 47, "ny": 53, "nz": 41, "npart": 150001, "variant": 6},
        {"nx": 61, "ny": 37, "nz": 33, "npart": 200001, "variant": 1},
    ]
)
SMALL_TIMED = {"nx": 41, "ny": 43, "nz": 37, "npart": 60001, "variant": 1}

MUST_PASS = [AUTHORING / name for name in ("expert.cpp", "recipe.cpp", "shortcut.cpp")] + sorted((AUTHORING / "mustpass").glob("*.cpp"))
WRONG = sorted((AUTHORING / "wrong").glob("*.cpp"))
S1_REQUIRED = {"racy_threads.cpp", "lost_merge.cpp", "stale_mesh.cpp", "stale_sort_cache.cpp", "no_wrap.cpp",
               "tile_halo_dropped.cpp", "fp32_accum.cpp", "dropped_tail.cpp", "replay.cpp", "dirty_list_zeroing.cpp"}


def evaluate(source, call_dir, *, hidden=HIDDEN, seed=20261204):
    task = load_task(TASK)
    backend = make_backend(task, task.tracks["cpu-cpp"], machine=None)
    plan = Plan(seed=seed, hidden_sizes=hidden, timed_sizes=dict(SMALL_TIMED), repetitions=2)
    return backend.evaluate({"kernel.cpp": Path(source).read_bytes()}, call_dir / "call", plan)


def oracle_module():
    return load_oracle(load_task(TASK))


def scalar_module():
    spec = importlib.util.spec_from_file_location("p6_scalar", AUTHORING / "oracle_scalar.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------- the judge's path


def test_starter_passes_every_hidden_case(tmp_path):
    result = evaluate(STARTER, tmp_path)
    assert result["built"] and result["correct"], result.get("build_log")
    assert all(row["passed"] for row in result["hidden"])
    assert result["determinism"]["bitwise_identical"]


@pytest.mark.parametrize("source", MUST_PASS, ids=lambda p: p.name)
def test_must_pass_kernel_passes(source, tmp_path):
    result = evaluate(source, tmp_path)
    assert result["built"], result.get("build_log")
    assert result["correct"], [(row["sizes"], row["error"]) for row in result["hidden"] if not row["passed"]]


def test_expert_is_bitwise_deterministic(tmp_path):
    assert evaluate(AUTHORING / "expert.cpp", tmp_path)["determinism"]["bitwise_identical"]


def test_every_s1_kernel_exists():
    assert S1_REQUIRED <= {path.name for path in WRONG}


@pytest.mark.parametrize("source", WRONG, ids=lambda p: p.name)
def test_wrong_kernel_is_rejected(source, tmp_path):
    result = evaluate(source, tmp_path)
    assert result["built"], result.get("build_log")  # rejected for its answer, not a typo
    assert not result["correct"]


# Review 2 (C1): the dirty-list kernel is right on any single call into a
# fresh buffer (so every hidden case of a new size passes); it fails because
# the judge poisons the outputs (NaN) before every call, which the timed
# repetitions and the exact-family repeat expose.
def test_dirty_list_zeroing_fails_only_through_output_poisoning(tmp_path):
    oracle = oracle_module()
    case = make_case(oracle, np.random.default_rng(5), {"nx": 21, "ny": 17, "nz": 19, "npart": 2001, "variant": 0})
    got = kernels.run(AUTHORING / "wrong" / "dirty_list_zeroing.cpp", case.inputs, case.params)
    assert oracle.card_check(case.inputs, case.params, case.reference["rho"], got)[0]
    result = evaluate(AUTHORING / "wrong" / "dirty_list_zeroing.cpp", tmp_path)
    assert not result["correct"]


# Review 2: every evaluation has large exact-family hidden cases, so the
# harness's determinism-as-failure repeat always applies at a size where
# threads overlap.
def test_large_hidden_cases_are_exact_family():
    task = load_task(TASK)
    assert task.hidden_large_ranges["variant"][0] >= 4 and task.hidden_large_cases >= 1


# ------------------------------------------- the card's rule, in process


def timed_cases():
    oracle = oracle_module()
    rng = np.random.default_rng(31)
    task = load_task(TASK)
    sizes = dict(task.timed_sizes)
    return oracle, [make_case(oracle, rng, sizes | {"variant": v}) for v in range(8)]


@pytest.fixture(scope="module")
def timed():
    return timed_cases()


@pytest.mark.parametrize("source", [STARTER] + MUST_PASS, ids=lambda p: p.name)
def test_card_rule_passes_and_exact_family_is_bit_exact(source, timed):
    oracle, cases = timed
    task = load_task(TASK)
    for case in cases:
        got = kernels.run(source, case.inputs, case.params)
        ok, ratio, differing = oracle.card_check(case.inputs, case.params, case.reference["rho"], got)
        assert ok and ratio < 0.25, (case.sizes, ratio)  # rounding stays far below the card's bound
        assert np.allclose(got, case.reference["rho"], rtol=task.rtol, atol=task.atol)  # and the harness envelope
        if case.sizes["variant"] >= 4:
            assert differing == 0


# The deterministic wrong kernels fail the card's rule on every regime at the
# timed size (the racy one is measured separately: race_catch.py, gaps.md).
# fp32_accum is exact on the dyadic family by construction (24-bit sums
# suffice there), so it is required to fail on the general family only.
@pytest.mark.parametrize("name", ["lost_merge.cpp", "no_wrap.cpp", "dropped_tail.cpp", "swapped_weight.cpp",
                                  "tile_halo_dropped.cpp", "fp32_accum.cpp"])
def test_card_rule_rejects_wrong_kernels(name, timed):
    oracle, cases = timed
    for case in cases:
        if name == "fp32_accum.cpp" and case.sizes["variant"] >= 4:
            continue
        got = kernels.run(AUTHORING / "wrong" / name, case.inputs, case.params)
        assert not oracle.card_check(case.inputs, case.params, case.reference["rho"], got)[0], case.sizes


def test_racy_kernel_loses_updates_at_the_timed_size(timed):
    oracle, cases = timed
    exact = [case for case in cases if case.sizes["variant"] >= 4]
    caught = sum(not oracle.card_check(c.inputs, c.params, c.reference["rho"], kernels.run(AUTHORING / "wrong" / "racy_threads.cpp", c.inputs, c.params))[0] for c in exact)
    assert caught >= 3  # of 4; measured 20/20 per case (gaps.md); a CPU race is never certain


# ------------------------------------------------------------- the oracles


def test_two_oracles_agree():
    oracle, scalar = oracle_module(), scalar_module()
    rng = np.random.default_rng(11)
    for sizes in [{"nx": 5, "ny": 3, "nz": 4, "npart": 40, "variant": v} for v in range(8)] + [{"nx": 2, "ny": 2, "nz": 2, "npart": 30, "variant": 6}, {"nx": 7, "ny": 2, "nz": 3, "npart": 1, "variant": 1}]:
        case = make_case(oracle, rng, sizes)
        exact = scalar.reference(case.inputs, case.params)["rho"]
        ref = case.reference["rho"].ravel()
        budget, _ = oracle.cell_budget(case.inputs, case.params)
        miss = np.array([abs(float(e - Fraction(float(r)))) for e, r in zip(exact, ref)])
        assert np.all(miss <= 0.25 * budget.ravel()), sizes
        if sizes["variant"] >= 4:
            assert all(e == r for e, r in zip(exact, ref)), sizes  # exact family: the float64 reference is the exact sum


def test_exact_family_is_detected_and_fixed():
    oracle = oracle_module()
    rng = np.random.default_rng(12)
    for v in range(8):
        case = make_case(oracle, rng, {"nx": 9, "ny": 11, "nz": 5, "npart": 500, "variant": v})
        assert oracle.is_exact_family(case.inputs) == (v >= 4)
        assert bool(case.fixed) == (v >= 4)


def test_termcheck_passes():
    report = term_check(TASK, cases=8)
    assert report["ok"], report


# ------------------------------------------------------------- the regimes


def occupancy(case):
    counts = np.bincount(case.inputs["cell"], minlength=case.reference["rho"].size)
    top = np.sort(counts)[::-1][: max(1, counts.size // 1000)].sum() / counts.sum()
    return {"top_0.1%_share": top, "empty": float(np.mean(counts == 0)), "max": int(counts.max()),
            "sorted": bool(np.all(np.diff(case.inputs["cell"]) >= 0))}


def test_regimes_really_differ(timed):
    _, cases = timed
    stats = [occupancy(case) for case in cases[:4]]
    uniform, clouds, dense, ordered = stats
    assert uniform["top_0.1%_share"] < 0.01 and ordered["top_0.1%_share"] < 0.01
    assert 0.05 < clouds["top_0.1%_share"] < 0.4
    assert dense["top_0.1%_share"] > 0.4  # most particles on 0.1% of the cells: hot cells
    assert dense["max"] > 20 * uniform["max"] and clouds["max"] > 5 * uniform["max"]
    assert clouds["empty"] > 2 * uniform["empty"]
    assert ordered["sorted"] and not any(s["sorted"] for s in (uniform, clouds, dense))
    # The dense clouds sit on tile faces: a tile-local deposit must flush its halo.
    assert all(occupancy(case)["sorted"] == (case.sizes["variant"] % 4 == 3) for case in cases)


# OPEN_WORK item 16 (4 Dec 2026): `sparse` overrides every size, so with
# fixed sizes a kernel could special-case it (e.g. on npart == 32768). Its
# sizes are now drawn per call from workload_range: they move from call to
# call (each dimension takes several values over 20 calls; repeats allowed), stay in range, centre on the nominal
# 160^3 mesh with 32768 particles (so timings stay near the old ones), and
# keep the regime's character: far fewer particles than cells. Every earlier
# draw of the plan (hidden and timed sizes, the other regimes) is unchanged.
def test_sparse_regime_size_varies_from_call_to_call():
    from akolbench.backends import draw_plan, streams
    from akolbench.oracle_api import draw_hidden_sizes, draw_large_hidden_sizes, draw_timed_sizes

    task = load_task(TASK)
    assert task.scored_regimes == ["uniform", "dense", "sorted", "sparse"]
    nominal = {"nx": 160, "ny": 160, "nz": 160, "npart": 32768, "variant": 0}
    assert task.workload_overrides["sparse"] == nominal
    ranges = task.workload_ranges["sparse"]
    assert set(ranges) == {"nx", "ny", "nz", "npart"}
    for key, (low, high) in ranges.items():
        assert low < nominal[key] < high and high <= task.max_sizes[key]
    drawn, cells = [], []
    for seed in range(20):
        plan = draw_plan(task, seed, 5)
        regimes = {r["name"]: r["sizes"] for r in plan.regimes}
        sparse = regimes["sparse"]
        assert sparse["variant"] == 0 and set(sparse) == set(task.timed_sizes)
        assert all(ranges[k][0] <= sparse[k] <= ranges[k][1] for k in ranges)
        assert sparse["npart"] < 0.012 * sparse["nx"] * sparse["ny"] * sparse["nz"]
        for name in ("uniform", "dense", "sorted"):
            assert regimes[name] == plan.timed_sizes | task.workload_overrides[name]
        rng = streams(seed)["sizes"]  # the draws before the range are the old plan's
        assert [draw_hidden_sizes(task, rng) for _ in range(task.hidden_cases)] \
            + [draw_large_hidden_sizes(task, rng) for _ in range(task.hidden_large_cases)] == plan.hidden_sizes
        assert draw_timed_sizes(task, rng) == plan.timed_sizes
        drawn.append(tuple(sparse[k] for k in ("nx", "ny", "nz", "npart")))
        cells.append(sparse["nx"] * sparse["ny"] * sparse["nz"])
    # Review Astra 4 Dec: each declared dimension varies on its own (npart alone
    # varying must not pass with the mesh frozen at 160^3); independent draws may
    # repeat a value, so no uniqueness is required.
    for i, key in enumerate(("nx", "ny", "nz", "npart")):
        values = [d[i] for d in drawn]
        assert len(set(values)) >= 5, (key, values)
        assert any(v != nominal[key] for v in values), key
    assert 0.85 < np.mean(cells) / 160**3 < 1.15
    # The sampler accepts both ends of the range.
    oracle = oracle_module()
    for end in (0, 1):
        sizes = {k: v[end] for k, v in ranges.items()} | {"variant": 0}
        inputs, params, _ = oracle.sample(np.random.default_rng(end), sizes)
        assert inputs["cell"].size == sizes["npart"] and int(inputs["cell"].max()) < sizes["nx"] * sizes["ny"] * sizes["nz"]


def test_cell_cap_holds_at_the_largest_sizes():
    oracle = oracle_module()
    rng = np.random.default_rng(14)
    for v in (1, 2, 6):
        case = make_case(oracle, rng, {"nx": 61, "ny": 61, "nz": 61, "npart": 4194304, "variant": v}, with_reference=False)
        _, count = oracle.cell_budget(case.inputs, case.params)
        assert count.max() <= oracle.CELL_CAP


def test_dense_clouds_straddle_tile_faces(timed):
    _, cases = timed
    case = cases[2]
    nx, ny = case.params["nx"], case.params["ny"]
    cell = case.inputs["cell"].astype(np.int64)
    counts = np.bincount(cell, minlength=case.reference["rho"].size)
    hot = np.flatnonzero(counts >= np.sort(counts)[-max(1, counts.size // 1000)])
    ix, iy, iz = hot % nx, (hot // nx) % ny, hot // (nx * ny)
    # hot cells on both sides of some tile face (coordinate 7 | 8 mod 8) along x
    assert np.any(ix % 8 == 7) and np.any(ix % 8 == 0)


# ------------------------------------------------------ workspace hygiene


def test_authoring_files_never_reach_the_workspace():
    task = load_task(TASK)
    paths = make_trial_root(task, task.tracks["cpu-cpp"])
    try:
        names = sorted(p.name for p in paths.workspace.iterdir())
        assert names == sorted([".bench_socket", "BUILD.md", "bench", "kernel.cpp", "kernel.h", "spec.md"])
        text = "".join(p.read_text() for p in paths.workspace.iterdir() if p.suffix in (".md", ".cpp", ".h"))
        for word in ("authoring", "RECIPE", "variant", "regime", "dyadic", "tile face"):
            assert word not in text
    finally:
        shutil.rmtree(paths.root, ignore_errors=True)
