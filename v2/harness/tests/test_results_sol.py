"""results/export_sessions.py recomputes the speed-of-light (SOL) time with the
corrected formulas of EXPERIMENT_DESIGN.md section 4.3 (5 Dec): compulsory bytes
over the whole timed call, a division weighted 4 flops.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from akolbench.taskspec import eval_formula, load_task

RESULTS = Path(__file__).resolve().parents[2] / "results"
spec = importlib.util.spec_from_file_location("export_sessions", RESULTS / "export_sessions.py")
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)

CAL = {"flops_per_second": 4.0e11, "bytes_per_second": 1.0e11}


@pytest.mark.parametrize("task, version, variables", [
    ("p5-mpspmv", "fmt", {"nbr": 48333.0, "row_blocks": 12.0, "R": 32.0, "variant": 1.0,
                          "nblocks": 579996.0, "n": 386664.0, "entries": 37119744.0, "regime": 1.0}),
    ("p5-mpspmv", "fmt", {"nbr": 7.0, "row_blocks": 3.0, "R": 1.0, "variant": 0.0,
                          "nblocks": 21.0, "n": 56.0, "entries": 1344.0, "regime": 0.0}),
    ("p7-sptrsv", "chained", {"nrows": 546029.0, "variant": 1.0, "R": 32.0, "nnz": 4629679.0}),
    ("p7-sptrsv", "chained", {"nrows": 10.0, "variant": 0.0, "R": 1.0, "nnz": 19.0}),
])
def test_export_formulas_match_the_current_task_yaml(task, version, variables):
    # The recompute and the judge must use the same formulas for the task versions in use.
    t = load_task(task)
    f = export.SOL[(task, version)]
    assert export.formula(f["flops"], variables) == eval_formula(t.sol_flops, variables)
    assert export.formula(f["bytes"], variables) == eval_formula(t.sol_bytes, variables)


def p7_result(nrows=1000, nnz=9000, R=32):
    """A minimal result.json of the chained P7 version, with the OLD (x R) work, as the screens recorded it."""
    old = {"flops": 2.0 * nnz * R, "bytes": (12.0 * nnz + 8 * (nrows + 1) + 16 * nrows) * R}
    sizes = {"nrows": nrows, "variant": 1, "R": R}
    old_sol = max(old["flops"] / CAL["flops_per_second"], old["bytes"] / CAL["bytes_per_second"])
    return {"environment": {"calibration": CAL},
            "hidden": [{"errors": {"outputs": {"x": {}, "xs": {}}}}],
            "regimes": {"rows": [{"name": "timed", "sizes": sizes, "correct": True, "candidate_median_seconds": 1e-4,
                                  "baseline_median_seconds": 1e-3, "sol_fraction": old_sol / 1e-4}]},
            "workloads": [{"name": "timed", "sizes": sizes, "work": old, "sol_seconds": old_sol}]}


def test_p7_counts_the_matrix_once_and_weights_the_division():
    nrows, nnz, R = 1000, 9000, 32
    m = (nrows + 3) // 4
    row = export.regime_rows("p7-sptrsv", p7_result(nrows, nnz, R))[0]
    by_hand_bytes = 12 * nnz + 8 * (nrows + 1) + 8 * nrows + 8 * nrows + 8 * m * R + 8 * m * R
    by_hand_flops = (2 * (nnz - nrows) + 4 * nrows) * R + 4 * m * (R - 1) + 2 * m
    assert row["bytes"] == by_hand_bytes and row["flops"] == by_hand_flops
    sol = max(by_hand_flops / CAL["flops_per_second"], by_hand_bytes / CAL["bytes_per_second"])
    assert row["sol_s"] == pytest.approx(sol) and row["sol_fraction"] == pytest.approx(sol / 1e-4)
    # The value the session saw is kept, labelled as recorded.
    assert row["sol_s_recorded"] == pytest.approx(((12 * nnz + 8 * (nrows + 1) + 16 * nrows) * R) / CAL["bytes_per_second"])
    assert row["sol_fraction_recorded"] > row["sol_fraction"]


def test_p5_counts_the_matrix_once():
    nbr, rb, R = 100, 12, 32
    nblocks, n = nbr * rb, 8 * nbr
    entries = 64 * nblocks
    old = {"flops": 2.0 * entries * R, "bytes": (8.0 * entries + 4 * nblocks + 16 * n) * R + 16 * nblocks}
    sizes = {"nbr": nbr, "row_blocks": rb, "R": R, "variant": 1}
    result = {"environment": {"calibration": CAL}, "hidden": [{"errors": {"outputs": {"y": {}, "fmt": {}}}}],
              "regimes": {"rows": [{"name": "timed", "sizes": sizes, "candidate_median_seconds": 1e-3}]},
              "workloads": [{"name": "timed", "sizes": sizes, "work": old, "sol_seconds": 1.0}]}
    row = export.regime_rows("p5-mpspmv", result)[0]
    assert row["bytes"] == 8 * entries + 4 * nblocks + 8 * (nbr + 1) + 8 * n * R + 8 * n * R + 16 * nblocks
    assert row["flops"] == 2 * entries * R + 3 * n * (R - 1)


def test_a_record_whose_sizes_do_not_reproduce_its_work_stops_the_export():
    # The dimensions not stored per regime are recovered from the recorded work; a
    # record that does not fit the old formula must not be silently recomputed.
    result = p7_result()
    result["workloads"][0]["work"]["bytes"] += 8
    with pytest.raises(SystemExit, match="do not reproduce"):
        export.regime_rows("p7-sptrsv", result)


def test_export_writes_regimes_tokens_and_first_correct(tmp_path):
    folder = tmp_path / "results"
    folder.mkdir()
    for name in ("export_sessions.py", "make_tables.py"):
        (folder / name).write_text((RESULTS / name).read_text())
    s = tmp_path / "trials" / "screen9-cpu" / "a"
    (s / "judge" / "submissions" / "01").mkdir(parents=True)
    (s / "judge" / "submissions" / "01" / "result.json").write_text(json.dumps(p7_result()))
    trial = {"trial_id": "a", "task": "p7-sptrsv", "model_requested": "anthropic/claude-opus-5-5", "replicate": 1,
             "steps": 9, "cost_usd": 0.5, "tokens": {"input": 1, "output": 2, "cache_read": 3, "cache_write": 4, "reasoning": 1},
             "per_step": [{"step": i, "cost_usd": 0.1} for i in range(1, 6)],
             "runs": [{"number": 1, "correct": False, "elapsed": 5.0, "agent_step": 2}],
             "submissions": [{"number": 1, "correct": True, "elapsed": 60.0, "agent_step": 4, "regime_speedups": [10.0]}]}
    (s / "trial.json").write_text(json.dumps(trial))
    subprocess.run([sys.executable, str(folder / "export_sessions.py"), f"screen9={s.parent}"], cwd=folder, check=True,
                   capture_output=True)
    row = json.loads((folder / "sessions.jsonl").read_text())
    assert row["tokens"]["cache_write"] == 4
    assert row["first_correct"] == {"kind": "submit", "number": 1, "agent_step": 4, "elapsed_s": 60.0,
                                    "cost_usd": pytest.approx(0.4)}
    sub = next(j for j in row["judged"] if j["kind"] == "submit")
    assert sub["regimes"][0]["name"] == "timed" and sub["regimes"][0]["sol_fraction"] < sub["regimes"][0]["sol_fraction_recorded"]
    assert "regimes" not in next(j for j in row["judged"] if j["kind"] == "run")  # no result.json for run 1
