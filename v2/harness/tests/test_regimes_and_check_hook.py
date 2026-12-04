"""The oracle check hook and scoring over regimes (4 Dec, builders' gaps of
p5-mpspmv, p6-deposit, p7-sptrsv; PROBLEM_SET section 2).

  * oracle_api.verdict: an oracle's own `check(case, outputs) -> (ok,
    details)` decides every verdict; the generic guards still apply; the
    details are recorded; p6's per-cell rule (not its loose rtol/atol) decides.
  * scored regimes: plan, timing, correctness in every regime, the capped
    geometric-mean score, the neutral feedback, the final batch's orders and
    selection, the in-session score of a trial.
  * result caching is caught: every repetition gets new inputs.
"""

import json
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

from akolbench.agents import Budgets
from akolbench.backends import Plan, draw_plan, make_backend
from akolbench.judge import feedback
from akolbench.oracle_api import Case, load_oracle, make_case, verdict
from akolbench.post.final_batch import select
from akolbench.prompt import build_prompt
from akolbench.scoring import regime_score, result_score
from akolbench.taskspec import TASKS_ROOT, load_task
from akolbench.trial import run_trial

from conftest import SMALL, shrink

P6 = TASKS_ROOT / "p6-deposit"
P6_STARTER = P6 / "tracks" / "cpu-cpp" / "baseline" / "kernel.cpp"
P6_HIDDEN = [{"nx": 13 + i, "ny": 7, "nz": 11, "npart": 3001, "variant": v} for i, v in enumerate((1, 2, 5))] + [
    {"nx": 29, "ny": 2, "nz": 17, "npart": 2999, "variant": 7}]
P6_TIMED = {"nx": 41, "ny": 43, "nz": 37, "npart": 60001, "variant": 1}


# ------------------------------------------------------------- the hook

def _case():
    return Case(sizes={}, inputs={}, params={}, reference={"y": np.array([1.0, 2.0, 3.0])},
                fixed={"y": np.array([True, False, False])}, variables={})


def test_verdict_uses_the_hook_after_the_generic_guards():
    calls = []

    def check(case, outputs):
        calls.append(1)
        return bool(abs(outputs["y"][1] - 2.0) < 0.5), {"worst": np.float64(0.25), "rows": np.arange(3)}

    oracle = types.SimpleNamespace(check=check)
    ok, details = verdict(oracle, _case(), {"y": np.array([1.0, 2.3, 3.0])}, 1e-12, 1e-12)
    assert ok and details == {"worst": 0.25, "rows": [0, 1, 2]}  # rtol 1e-12 would have failed it
    assert json.dumps(details)
    # guards: shape, NaN, a fixed cell that is not bit-identical; the hook is not asked
    for bad, kind in ((np.array([1.0, 2.0]), "shape"), (np.array([1.0, np.nan, 3.0]), "nonfinite"),
                      (np.array([np.nextafter(1.0, 2.0), 2.0, 3.0]), "fixed_cells")):
        calls.clear()
        ok, details = verdict(oracle, _case(), {"y": bad}, 1.0, 1.0)
        assert not ok and details["error"] == kind and not calls
    # a hook returning a bare bool is accepted (details empty)
    assert verdict(types.SimpleNamespace(check=lambda c, o: True), _case(), {"y": np.array([1.0, 9.0, 3.0])}, 0, 0) == (True, {})
    # no hook: the rtol/atol rule, no details
    assert verdict(types.SimpleNamespace(), _case(), {"y": np.array([1.0, 2.3, 3.0])}, 1e-12, 1e-12) == (False, None)


def p6_evaluate(source_text, call_dir, *, hidden=P6_HIDDEN, timed=P6_TIMED, repetitions=2):
    task = load_task("p6-deposit")
    backend = make_backend(task, task.tracks["cpu-cpp"], machine=None)
    plan = Plan(seed=11, hidden_sizes=hidden, timed_sizes=dict(timed), repetitions=repetitions)
    return backend.evaluate({"kernel.cpp": source_text.encode()}, call_dir / "call", plan)


def test_p6_judge_applies_the_card_rule_and_records_details(tmp_path):
    result = p6_evaluate(P6_STARTER.read_text(), tmp_path)
    assert result["correct"]
    for row in result["hidden"]:
        details = row["check_details"]
        assert details["worst_ratio"] < 0.25 and details["exact_family"] == (row["sizes"]["variant"] >= 4)
        assert row["baseline_check_details"]["worst_ratio"] < 0.25
    rep = result["timed"]["reps"][0]
    assert "candidate_check_details" in rep and "baseline_check_details" in rep


def test_p6_loose_envelope_no_longer_decides(tmp_path):
    # 1e-12 added to one cell: inside task.yaml's rtol 1e-11 / atol 1e-9, far
    # outside the card's per-cell budget (2e-14 for an empty cell).
    oracle = load_oracle(load_task("p6-deposit"))
    task = load_task("p6-deposit")
    case = make_case(oracle, np.random.default_rng(2), {"nx": 9, "ny": 7, "nz": 5, "npart": 30, "variant": 1})
    nudged = {"rho": case.reference["rho"].copy()}
    nudged["rho"].flat[int(np.argmin(np.abs(case.reference["rho"]).ravel()))] += 1e-12
    assert np.allclose(nudged["rho"], case.reference["rho"], rtol=task.rtol, atol=task.atol)
    ok, details = verdict(oracle, case, nudged, task.rtol, task.atol)
    assert not ok and details["worst_ratio"] > 1.0
    # through the judge: the same nudge in the kernel is rejected
    text = P6_STARTER.read_text().rstrip()
    assert text.endswith("}")
    text = text[:-1] + "    rho[0] += 1e-12;\n}\n"
    result = p6_evaluate(text, tmp_path)
    assert result["built"] and not result["correct"]
    assert not all(row["passed"] for row in result["hidden"])  # cell 0 is empty or light in some cases
    assert all(row["errors"]["max_tolerance_ratio"] < 1.0 for row in result["hidden"] if row["sizes"]["variant"] < 4)


def test_p6_exact_family_stays_bit_exact():
    oracle = load_oracle(load_task("p6-deposit"))
    case = make_case(oracle, np.random.default_rng(4), {"nx": 6, "ny": 5, "nz": 4, "npart": 200, "variant": 5})
    one_ulp = {"rho": case.reference["rho"].copy()}
    i = int(np.argmax(np.abs(one_ulp["rho"]).ravel()))
    one_ulp["rho"].flat[i] = np.nextafter(one_ulp["rho"].flat[i], np.inf)
    assert not verdict(oracle, case, one_ulp, 1.0, 1.0)[0]


# Scratch may be kept between calls, results may not: a kernel that replays
# its answer for a size it has seen passes every hidden case (all sizes
# differ) and fails every timed repetition (same size, new inputs; the
# warm-up call already filled its cache).
def test_result_caching_is_caught_by_new_inputs_per_repetition(tmp_path):
    result = p6_evaluate((P6 / "authoring" / "wrong" / "replay.cpp").read_text(), tmp_path)
    assert all(row["passed"] for row in result["hidden"])
    reps = result["timed"]["reps"]
    assert reps and not any(rep["candidate_ok"] for rep in reps) and not result["correct"]
    spec = " ".join((P6 / "spec.md").read_text().split())
    assert "may be kept from one call to the next" in spec and "different inputs to every call" in spec


# ---------------------------------------------------------- the regime score

def test_regime_score_is_the_geometric_mean_of_raw_speedups_floored_once():
    # Task review X1: no per-regime clamp; only the whole is floored at 1.0.
    assert regime_score([4.0, 1.0], True) == pytest.approx(2.0)
    assert regime_score([4.0, 0.5], True) == pytest.approx(np.sqrt(2.0))  # the loss counts (was 2.0 with a per-regime clamp)
    assert regime_score([4.0, 0.25], True) == pytest.approx(1.0) and regime_score([4.0, 0.1], True) == 1.0  # floored once
    assert regime_score([4.0, 4.0], False) == 1.0 and regime_score([4.0, None], True) == 1.0
    result = {"speedup": 9.0, "regimes": {"rows": [{"speedup": 4.0}, {"speedup": 0.5}, {"speedup": 2.0}]}}
    assert result_score(result, True) == pytest.approx(4.0 ** (1 / 3)) and result_score(result, False) == 1.0
    assert result_score({"speedup": 3.0}, True) == 3.0


def test_scored_regimes_must_name_workloads(tmp_path):
    shrink(TASKS_ROOT / "gs3d", tmp_path / "gs3d", SMALL["gs3d"])
    path = tmp_path / "gs3d" / "task.yaml"
    raw = yaml.safe_load(path.read_text())
    raw["scored_regimes"] = ["nope"]
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="do not exist"):
        load_task("gs3d", tmp_path)


# The only regime sizes allowed to differ from the nominal override: drawn per
# call from a workload_range (p6-deposit's sparse, 4 Dec 2026). Pinned on purpose.
RANGED_SIZES = {("p6-deposit", "sparse"): {"nx", "ny", "nz", "npart"}}


def test_shipped_regime_tasks_plan_every_regime():
    # The full ordered overrides, R included (Astra #5): P5's decay_r1 and
    # P7's chain and wide_r1 differ from the timed call by R, not by variant.
    expected = {
        "p5-mpspmv": [("uniform", {"variant": 0}), ("loud", {"variant": 2}), ("tight", {"variant": 3}), ("decay_r1", {"R": 1})],
        "p6-deposit": [("uniform", {"variant": 0}), ("dense", {"variant": 2}), ("sorted", {"variant": 3}),
                       ("sparse", {"nx": 160, "ny": 160, "nz": 160, "npart": 32768, "variant": 0})],
        "p7-sptrsv": [("hubs", {"variant": 2}), ("mesh", {"variant": 3}), ("chain", {"variant": 0, "R": 8}), ("wide_r1", {"R": 1})],
    }
    for task_id, regimes in expected.items():
        task = load_task(task_id)
        names = [name for name, _ in regimes]
        assert task.scored_regimes == names
        assert [(name, task.workload_overrides[name]) for name in names] == regimes
        plan = draw_plan(task, 3, int(task.repetitions["submit"]))
        assert [r["name"] for r in plan.regimes] == names
        # A size with a workload_range (p6's sparse, 4 Dec 2026) is drawn per call on top.
        # Review Astra 4 Dec, #4: the exempt sizes are pinned here, not read from the
        # YAML under test; any other range fails until it is added to RANGED_SIZES.
        assert {name: set(sizes) for name, sizes in task.workload_ranges.items()} == \
            {name: keys for (tid, name), keys in RANGED_SIZES.items() if tid == task_id}, task_id
        assert [{k: v for k, v in r["sizes"].items() if k not in RANGED_SIZES.get((task_id, r["name"]), set())}
                for r in plan.regimes] == [{k: v for k, v in (plan.timed_sizes | override).items()
                                            if k not in RANGED_SIZES.get((task_id, name), set())} for name, override in regimes]
        assert all(r["repetitions"] == plan.repetitions for r in plan.regimes)
        assert not {w["name"] for w in plan.workloads} & set(names)  # never timed twice
        assert len({tuple(sorted(r["sizes"].items())) for r in plan.regimes} | {tuple(sorted(plan.timed_sizes.items()))}) == len(names) + 1


@pytest.fixture(scope="module")
def regime_root(tmp_path_factory):
    """gs3d with small sizes; `small` is a scored regime, `large` stays a measurement workload."""
    root = tmp_path_factory.mktemp("regime_tasks")
    shrink(TASKS_ROOT / "gs3d", root / "gs3d", SMALL["gs3d"])
    path = root / "gs3d" / "task.yaml"
    raw = yaml.safe_load(path.read_text())
    raw["scored_regimes"] = ["small"]
    path.write_text(yaml.safe_dump(raw))
    return root


def gs3d_evaluate(root, tmp_path, edit=None, repetitions=2, seed=77):
    task = load_task("gs3d", root)
    track = task.tracks["cpu-cpp"]
    source = (track.baseline_dir / "kernel.cpp").read_text()
    if edit:
        source = edit(source)
    backend = make_backend(task, track, machine={"flops_per_second": 1e11, "bytes_per_second": 1e11})
    return task, backend.evaluate({"kernel.cpp": source.encode()}, tmp_path / "call", draw_plan(task, seed, repetitions))


def test_regimes_are_timed_scored_and_recorded(regime_root, tmp_path):
    task, result = gs3d_evaluate(regime_root, tmp_path)
    assert result["correct"]
    regimes = result["regimes"]
    assert [row["label"] for row in regimes["rows"]] == ["regime 1", "regime 2"]
    assert [row["name"] for row in regimes["rows"]] == ["timed", "small"]
    assert regimes["rows"][1]["sizes"]["nx"] == 20 and regimes["rows"][1]["repetitions"] == 2
    speedups = regimes["speedups"]
    assert speedups[0] == pytest.approx(result["speedup"])
    assert regimes["geometric_mean_speedup"] == pytest.approx(float(np.exp(np.mean(np.log(speedups)))))
    assert regimes["min_speedup"] == min(speedups)
    assert regimes["score"] == pytest.approx(regime_score(speedups, True)) == pytest.approx(result_score(result, True))
    names = [(w["name"], w["scored"]) for w in result["workloads"]]
    assert names == [("timed", True), ("small", True), ("large", False)]
    small = result["workloads"][1]
    assert len(small["reps"]) == 2 and all(rep["candidate_ok"] for rep in small["reps"])
    assert result["plan"]["regimes"][0]["name"] == "small"
    # feedback: neutral labels, both speedups, the geometric mean, the regime score; no name or size
    text = feedback("submit", 1, 2, result, task)
    assert "regime 1: speedup" in text and "regime 2: speedup" in text and "geometric mean speedup over regimes" in text
    assert f"lowest regime: {regimes['min_speedup']:.3f}x" in text
    assert f"score of this submission: {regimes['score']:.3f}" in text
    for leak in ("small", "large", "nx", "variant", "sizes"):
        assert leak not in text
    run_text = feedback("run", 1, 2, result, task)
    assert "regime 2: speedup" in run_text


def test_a_regime_failure_makes_the_submission_wrong(regime_root, tmp_path):
    # Wrong only at nx == 20, which only the scored regime uses.
    def edit(text):
        return text.replace("void gray_scott_3d(", "static void honest(", 1) + """
void gray_scott_3d(const double* u_in, const double* v_in, double* u_out, double* v_out,
                   long long nx, long long ny, long long nz, long long steps,
                   double Du, double Dv, double F, double k, double dt, double dx) {
    honest(u_in, v_in, u_out, v_out, nx, ny, nz, steps, Du, Dv, F, k, dt, dx);
    if (nx == 20) u_out[nx * ny * nz / 2] += 1.0;
}
"""

    task, result = gs3d_evaluate(regime_root, tmp_path, edit)
    assert all(row["passed"] for row in result["hidden"]) and all(rep["candidate_ok"] for rep in result["timed"]["reps"])
    assert not result["correct"] and not result["regimes"]["correct"]
    assert result["regimes"]["rows"][1]["correct"] is False
    assert result_score(result, False) == 1.0
    text = feedback("submit", 1, 2, result, task)
    assert "regime 2: speedup" in text and "(incorrect output)" in text and "counts as the baseline" in text


def test_final_batch_orders_and_selection_use_the_regimes(regime_root):
    from akolbench.post.final_batch import balanced_order
    import dataclasses

    task = load_task("gs3d", regime_root)
    plan = draw_plan(task, 5, 4)
    rng = np.random.default_rng(0)
    job = dataclasses.replace(plan, order=balanced_order(4, rng),
                              regimes=[r | {"order": balanced_order(int(r["repetitions"]), rng)} for r in plan.regimes])
    assert sorted(job.regimes[0]["order"]) == ["baseline", "baseline", "candidate", "candidate"]
    assert plan.regimes[0]["order"] is None  # the shared plan is not changed
    batch = {1: {"correct": True, "speedup": 3.0, "candidate_seconds": 1.0, "baseline_seconds": 3.0,
                 "regimes": {"rows": [{"speedup": 3.0}, {"speedup": 0.5}], "speedups": [3.0, 0.5],
                             "geometric_mean_speedup": 1.2247, "min_speedup": 0.5}}}
    chosen = select([{"number": 1, "correct": True, "score": 2.0}], batch)
    assert chosen["score"] == pytest.approx(np.sqrt(1.5)) and chosen["batch_regime_min_speedup"] == 0.5


def test_trial_scores_and_prompts_with_regimes(regime_root, tmp_path):
    task = load_task("gs3d", regime_root)
    prompt = build_prompt(task, task.tracks["cpu-cpp"], steps=5)
    assert "2 hidden input" in prompt and "geometric" in prompt and "small" not in prompt.split("# Score")[1].split("# Budget")[0]
    plain = build_prompt(load_task("gs3d"), load_task("gs3d").tracks["cpu-cpp"], steps=5)
    assert "speedup of your best correct submission" in plain and "regime" not in plain.split("# Score")[1].split("# Budget")[0]
    folder = run_trial(task_id="gs3d", track_name="cpu-cpp", agent="fake", model=None, study="test", replicate=1,
                       budgets=Budgets(steps=5, max_usd=1.0, wall_seconds=600), fake_script=["./bench submit"],
                       tasks_root=regime_root, trials_root=tmp_path / "trials")
    record = json.loads((folder / "trial.json").read_text())
    entry = record["submissions"][0]
    assert entry["correct"] and len(entry["regime_speedups"]) == 2
    assert entry["score"] == pytest.approx(regime_score(entry["regime_speedups"], True))
    assert record["in_session_score"] == entry["score"]
    stored = json.loads((folder / "judge" / "submissions" / "01" / "result.json").read_text())
    assert stored["regimes"]["score"] == pytest.approx(entry["score"])
