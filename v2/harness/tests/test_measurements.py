"""The measurement-only records (MEASUREMENTS.md). Nothing here may change a
verdict, a score or the agent's feedback; these tests check both that the
numbers are recorded and right, and that the feedback text did not move."""

import json
import shutil
import types
from pathlib import Path

import numpy as np
import pytest
import yaml
from minisweagent.models.test_models import DeterministicModel

from akolbench.agents import Budgets
from akolbench.backends import draw_plan, make_backend, streams
from akolbench.code_features import code_features, count_features, diff_stats
from akolbench.judge import feedback
from akolbench.llm import usage_of
from akolbench.measurements import (bitwise_diff, case_errors, command_category, environment, error_profile,
                                    progress_summary, result_digest, sample_stats)
from akolbench.oracle_api import Case, load_oracle
from akolbench.taskspec import TASKS_ROOT, load_task
from akolbench.trial import _excluded_seconds, run_trial

MACHINE = {"flops_per_second": 1e11, "bytes_per_second": 1e11}


def evaluate(tasks_root, tmp_path, task_id, track_name, edit=None, repetitions=2, seed=4242):
    task = load_task(task_id, tasks_root)
    track = task.tracks[track_name]
    sources = {name: (track.baseline_dir / name).read_bytes() for name in track.editable}
    if edit:
        name = track.editable[0]
        sources[name] = edit(sources[name].decode()).encode()
    backend = make_backend(task, track, machine=MACHINE)
    return backend.evaluate(sources, tmp_path / "call", draw_plan(task, seed, repetitions))


# ------------------------------------------------------------- unit: errors

def test_error_profile_numbers_by_hand():
    ref = np.array([1.0, 2.0, 0.0, -4.0])
    got = np.array([1.0, 2.0 + 2e-9, 1e-12, -4.0])
    row = error_profile(got, ref, rtol=1e-9, atol=1e-12)
    diff = np.array([0.0, 2e-9, 1e-12, 0.0])
    assert row["max_abs_error"] == pytest.approx(2e-9)
    assert row["relative_l2_error"] == pytest.approx(np.linalg.norm(diff) / np.linalg.norm(ref))
    assert row["max_rel_error"] == pytest.approx(1e-9)  # over cells with ref != 0
    assert row["reference_zero_count"] == 1 and row["exact_match_count"] == 2
    # tolerance ratio |d| / (atol + rtol |ref|): cell 2 is 2e-9 / (1e-12 + 2e-9) < 1, cell 3 is exactly 1
    assert row["max_tolerance_ratio"] == pytest.approx(1.0) and row["outside_tolerance_count"] == 0
    assert row["max_ulp_error"] >= 1.0 and row["nonfinite_count"] == 0
    bad = error_profile(np.array([np.nan, 2.0, 0.0, -4.0]), ref, rtol=1e-9, atol=1e-12)
    assert bad["nonfinite_count"] == 1 and bad["max_abs_error"] == "inf" and bad["outside_tolerance_count"] == 1


def test_case_errors_worst_over_outputs_and_fixed_cells():
    mask = np.array([True, False, False, True])
    case = Case(sizes={}, inputs={}, params={}, reference={"a": np.ones(4), "b": np.full(4, 2.0)},
                fixed={"a": mask}, variables={})
    got = {"a": np.array([1.0 + 1e-15, 1.0, 1.0, 1.0]), "b": np.array([2.0, 2.0, 2.0, 2.5])}
    errors = case_errors(case, got, 1e-9, 1e-12)
    assert errors["max_abs_error"] == pytest.approx(0.5)  # from b
    assert errors["outputs"]["a"]["fixed_cells_bit_identical"] is False  # 1e-15 on a fixed cell changes the bits
    assert errors["outputs"]["b"]["outside_tolerance_count"] == 1


def test_bitwise_diff_sees_one_ulp_and_ignores_nothing():
    a = {"x": np.linspace(0, 1, 100)}
    same = bitwise_diff(a, {"x": a["x"].copy()})
    assert same == {"bitwise_identical": True, "max_abs_difference": 0.0, "differing_elements": 0}
    b = a["x"].copy()
    b[7] = np.nextafter(b[7], 2.0)
    diff = bitwise_diff(a, {"x": b})
    assert not diff["bitwise_identical"] and diff["differing_elements"] == 1
    assert diff["max_abs_difference"] == pytest.approx(np.spacing(a["x"][7]))
    zero = bitwise_diff({"x": np.array([0.0])}, {"x": np.array([-0.0])})  # equal values, different bits
    assert not zero["bitwise_identical"] and zero["max_abs_difference"] == 0.0


def test_sample_stats():
    stats = sample_stats([1.0, 2.0, 4.0])
    assert stats["median"] == 2.0 and stats["min"] == 1.0 and stats["max"] == 4.0 and stats["n"] == 3
    assert stats["sd"] == pytest.approx(np.std([1.0, 2.0, 4.0], ddof=1))


# ------------------------------------------------------ unit: code features

CPP = b"""
#include <thread>
#include <atomic>
#include <arm_neon.h>
// #pragma omp parallel for   <- a comment: not counted
/* std::thread in a block comment: not counted */
template <int B> static void tile(const double* __restrict__ a, double* __restrict__ b) {
  float64x2_t v = vld1q_f64(a);
  vst1q_f64(b, vfmaq_f64(v, v, v));
}
#pragma omp parallel for simd
void run(double* a) {
  std::atomic<int> n{0};
  std::thread t([&] { n++; });
  t.join();
  std::memcpy(a, a + 1, 8);
}
"""

CUDA = b"""
__global__ void __launch_bounds__(256) k(float* out) {
  extern __shared__ float tile[];
  __shared__ float s;
  tile[threadIdx.x] = out[threadIdx.x];
  __syncthreads();
  float v = __shfl_down_sync(0xffffffff, tile[0], 1);
  atomicAdd(out, v);
}
void go(float* o) { k<<<1, 256>>>(o); }
"""

JULIA = b"""
function k(out)
    s = CuDynamicSharedArray(Float64, 32)
    sync_threads()
    CUDA.@atomic out[1] += s[1]
    return nothing
end
@cuda threads=32 k(out)  # @cuda in a comment is not counted
"""

TRITON = b"""
@triton.jit
def k(x_ptr, y_ptr, BLOCK: tl.constexpr):
    a = tl.load(x_ptr)
    c = tl.dot(a, a)
    tl.atomic_add(y_ptr, tl.sum(c))
"""


def test_code_feature_counts_per_language():
    cpp = count_features({"kernel.cpp": CPP})
    assert cpp["omp_pragma"] == 1 and cpp["omp_parallel"] == 1 and cpp["omp_simd"] == 1  # the commented one is skipped
    assert cpp["std_thread"] == 1 and cpp["atomic_cpp"] == 1 and cpp["memcpy"] == 1
    assert cpp["restrict"] == 2 and cpp["template"] == 1
    assert cpp["simd_neon_intrinsic"] >= 4  # float64x2_t, vld1q_f64, vst1q_f64, vfmaq_f64
    cuda = count_features({"kernel.cu": CUDA})
    assert cuda["cuda_shared"] == 2 and cuda["cuda_syncthreads"] == 1 and cuda["cuda_atomic"] == 1
    assert cuda["cuda_warp_shuffle"] == 1 and cuda["cuda_launch"] == 1 and cuda["cuda_launch_bounds"] == 1
    julia = count_features({"kernel.jl": JULIA})
    assert julia["julia_cuda_launch"] == 1 and julia["julia_shared_array"] == 1
    assert julia["julia_sync_threads"] == 1 and julia["julia_atomic"] == 1
    triton = count_features({"kernel.py": TRITON})
    assert triton["triton_jit"] == 1 and triton["triton_dot"] == 1 and triton["triton_atomic"] == 1
    assert triton["triton_load_store"] == 1 and triton["triton_reduce"] == 1 and triton["triton_constexpr"] == 1


def test_diff_stats_against_the_starter():
    starter = {"k.cpp": b"a\nb\nc\n"}
    stats = diff_stats({"k.cpp": b"a\nB\nc\nd\n"}, starter)
    assert stats["lines_added"] == 2 and stats["lines_removed"] == 1 and stats["files_changed"] == 1
    assert diff_stats(starter, starter)["lines_changed"] == 0
    features = code_features({"k.cpp": b"a\nB\nc\nd\n"}, starter)
    assert features["total_lines"] == 4 and set(features["counts"]) == set(features["starter_counts"])


# --------------------------------------------------- unit: steps, progress

@pytest.mark.parametrize("command,category", [
    ("./bench submit", "judge-submit"),
    ("clang++ -O2 kernel.cpp -o k && ./bench run", "judge-run"),
    ("./bench check", "judge-check"),
    ("./bench status", "judge-status"),
    ("clang++ -O2 -c kernel.cpp", "build"),
    ("cat > kernel.cpp << 'EOF'\nint x;\nEOF", "edit"),
    ("sed -i '' 's/a/b/' kernel.cpp", "edit"),
    ("python3 test.py", "local-run"),
    ("cat kernel.cpp", "read"),
    ("sed -n 1,40p spec.md", "read"),
    ("echo hello", "other"),
    (None, "none"),
])
def test_command_category(command, category):
    assert command_category(command) == category


def step(n, cost=0.01, tokens=100, t=0.0):
    return {"step": n, "started": 1000.0 + t, "ended": 1001.0 + t, "cost_usd": cost,
            "tokens": {"input": tokens, "output": 10, "reasoning": 4, "cache_read": 0, "cache_write": 0}}


def test_progress_summary_first_correct_streak_and_curves():
    per_step = [step(i, t=10.0 * i) for i in range(1, 7)]
    runs = [{"number": 1, "correct": False, "speedup": None, "score": 1.0, "agent_step": 2, "t": 1025.0},
            {"number": 2, "correct": True, "speedup": 2.0, "score": 2.0, "agent_step": 3, "t": 1035.0}]
    subs = [{"number": 1, "correct": True, "speedup": 1.5, "score": 1.5, "agent_step": 4, "t": 1045.0},
            {"number": 2, "correct": True, "speedup": 3.0, "score": 3.0, "agent_step": 5, "t": 1055.0},
            {"number": 3, "correct": True, "speedup": 2.5, "score": 2.5, "agent_step": 6, "t": 1065.0}]
    compactions = [{"after_step": 2, "summary_usage": {"input": 1000, "output": 0}, "summary_cost_usd": 0.5}]
    out = progress_summary(per_step=per_step, runs=runs, submissions=subs, compactions=compactions, started=1000.0)
    first = out["first_correct_judged"]
    assert first["iteration"] == 2 and first["kind"] == "run" and first["agent_step"] == 3
    assert first["seconds_from_start"] == pytest.approx(35.0)
    assert first["tokens"] == 3 * 110 + 1000  # three steps plus the compaction before step 3
    assert first["cost_usd"] == pytest.approx(0.03 + 0.5)
    assert out["first_correct_iteration"] == 2 and out["tokens_to_correctness"] == first["tokens"]
    assert out["first_correct_submission"]["number"] == 1 and out["first_correct_submission"]["agent_step"] == 4
    assert out["incumbent_speedup"] == 3.0 and out["best_submission_score"] == 3.0
    assert out["no_improvement_streak"] == 1  # submission 3 (2.5) did not beat 3.0
    curve = out["best_so_far_by_step"]
    assert [p["step"] for p in curve] == [1, 2, 3, 4, 5, 6]
    assert [p["best_submission_score"] for p in curve] == [1.0, 1.0, 1.0, 1.5, 3.0, 3.0]
    assert [p["incumbent_speedup"] for p in curve] == [None, None, 2.0, 2.0, 3.0, 3.0]
    dollars = out["best_so_far_by_dollars"]
    assert [d["step"] for d in dollars] == [1, 3, 4, 5]
    assert all(a["cost_usd"] < b["cost_usd"] for a, b in zip(dollars, dollars[1:]))


def test_reasoning_tokens_are_read_and_not_priced_twice():
    usage = types.SimpleNamespace(prompt_tokens=120, completion_tokens=50, cache_read_input_tokens=20,
                                  cache_creation_input_tokens=0,
                                  completion_tokens_details=types.SimpleNamespace(reasoning_tokens=30))
    got = usage_of(types.SimpleNamespace(usage=usage))
    assert got == {"input": 100, "output": 50, "cache_read": 20, "cache_write": 0, "reasoning": 30}
    from akolbench.llm import cost_of
    assert cost_of("anthropic/claude-opus-5-5", got) == pytest.approx((100 * 4 + 50 * 20 + 20 * 0.2) / 1e6)


def test_measurement_seconds_are_left_out_of_the_wall_time(tmp_path):
    (tmp_path / "judge").mkdir()
    rows = [{"event": "submit", "queue_seconds": 1.0, "build_seconds": 2.0, "measurement_seconds": 4.0},
            {"event": "check", "build_seconds": 0.5}]
    (tmp_path / "judge" / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert _excluded_seconds(tmp_path) == pytest.approx(7.5)


# ------------------------------------------------- unit: tasks and plans

# The only regime sizes allowed to differ from the nominal override (drawn per
# call from a workload_range). Pinned on purpose; a new range must be added here.
RANGED_SIZES = {("p6-deposit", "sparse"): {"nx", "ny", "nz", "npart"}}


# Structure, not names: size-style workloads (small, large) and regime-style
# ones (uniform, sorted, chain, ...) are both valid; scored regimes are timed
# as regimes, never again as unscored workloads.
def test_shipped_tasks_have_valid_extra_workloads():
    for folder in sorted(TASKS_ROOT.iterdir()):
        if not (folder / "task.yaml").exists():
            continue
        task = load_task(folder.name)
        assert task.workloads, task.id
        assert all(isinstance(name, str) and name and name != "timed" for name in task.workloads), task.id
        assert set(task.scored_regimes) <= set(task.workloads), task.id
        oracle = load_oracle(task)
        for sizes in task.workloads.values():
            assert set(sizes) == set(task.timed_sizes)
            assert all(sizes[k] <= task.max_sizes[k] for k in sizes if k in task.max_sizes)
            inputs, _, _ = oracle.sample(np.random.default_rng(0), sizes)  # the sampler accepts the size
            assert all(np.all(np.isfinite(a)) for a in inputs.values() if a.dtype.kind == "f")
        submit = int(task.repetitions["submit"])
        plan = draw_plan(task, 1, submit)
        unscored = [name for name in task.workloads if name not in task.scored_regimes]
        assert [w["name"] for w in plan.workloads] == unscored
        workload_reps = min(submit, int(task.repetitions.get("workload", 3)))
        assert all(w["repetitions"] == workload_reps for w in plan.workloads)
        assert all(w["repetitions"] <= 2 for w in draw_plan(task, 1, 2).workloads)  # never more than the call's own
        assert [r["name"] for r in plan.regimes] == task.scored_regimes
        # Review Astra 4 Dec, #4: sizes drawn per call are exempt from equality only
        # where pinned here (p6's sparse), never because the YAML under test says so.
        assert {name: set(sizes) for name, sizes in task.workload_ranges.items()} == \
            {name: keys for (tid, name), keys in RANGED_SIZES.items() if tid == task.id}, task.id
        for regime in plan.regimes:  # the call's drawn size with the regime's override on top
            exempt = RANGED_SIZES.get((task.id, regime["name"]), set())
            ranges = task.workload_ranges.get(regime["name"], {})
            expected = plan.timed_sizes | task.workload_overrides[regime["name"]]
            assert {k: v for k, v in regime["sizes"].items() if k not in exempt} == {k: v for k, v in expected.items() if k not in exempt}
            assert all(low <= regime["sizes"][k] <= high for k, (low, high) in ranges.items())
            assert all(regime["sizes"][k] <= task.max_sizes[k] for k in regime["sizes"] if k in task.max_sizes)
            assert 1 <= regime["repetitions"] <= submit


def test_workload_keys_are_checked_and_old_task_files_load(tasks_root, tmp_path):
    shutil.copytree(tasks_root / "gs3d", tmp_path / "gs3d")
    path = tmp_path / "gs3d" / "task.yaml"
    raw = yaml.safe_load(path.read_text())
    raw["sizes"]["workloads"] = {"bad": {"nq": 3}}
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="does not have"):
        load_task("gs3d", tmp_path)
    raw["sizes"]["workloads"] = {"huge": {"nx": 100000}}
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="exceeds"):
        load_task("gs3d", tmp_path)
    raw["sizes"].pop("workloads")
    path.write_text(yaml.safe_dump(raw))
    assert draw_plan(load_task("gs3d", tmp_path), 3, 2).workloads == []


def test_new_random_streams_leave_the_old_ones_unchanged():
    old = [np.random.default_rng(c) for c in np.random.SeedSequence(77).spawn(5)]
    new = streams(77)
    for rng, name in zip(old, ("sizes", "hidden_inputs", "timed_inputs", "slices", "order")):
        assert rng.integers(0, 2**62) == new[name].integers(0, 2**62)


def test_environment_fingerprint_fields():
    env = environment(build_command="clang++ -O2 -std=c++17 -o candidate kernel.cpp", backend="local-cpu")
    assert env["cpu_model"] and env["logical_cores"] and env["os"] and env["judge_numpy"] == np.__version__
    assert env["compiler"] == "clang++" and env["compile_flags"][:2] == ["-O2", "-std=c++17"]
    assert env["compiler_version"] and "clang" in env["compiler_version"].lower()
    for key in ("gpu_name", "gpu_driver", "gpu_sm_clock_mhz", "gpu_memory_clock_mhz"):
        assert key in env and env[key] is None  # placeholders: no GPU here


# ------------------------------------------------ backend: real evaluations

def test_baseline_evaluation_records_every_measurement(tasks_root, tmp_path):
    result = evaluate(tasks_root, tmp_path, "gs3d", "cpu-cpp")
    assert result["correct"]
    # per hidden case: sizes, params, tolerance, candidate and baseline error profiles
    for row in result["hidden"]:
        assert row["rtol"] == 1e-9 and row["atol"] == 1e-12 and "Du" in row["params"] and row["raw_seconds"] > 0
        for key in ("errors", "baseline_errors"):
            out = row[key]["outputs"]["U_out"]
            assert out["dtype"] == "float64" and out["shape"] == [row["sizes"]["nz"], row["sizes"]["ny"], row["sizes"]["nx"]]
            assert out["max_tolerance_ratio"] < 1.0 and out["fixed_cells_bit_identical"]
            assert {"relative_l2_error", "max_abs_error", "max_rel_error", "max_ulp_error"} <= set(out)
        # the baseline against itself: identical rounding, so identical errors
        assert row["errors"]["relative_l2_error"] == row["baseline_errors"]["relative_l2_error"]
    # determinism: the large hidden case twice more, bit for bit
    det = result["determinism"]
    assert det["checked"] and det["bitwise_identical"] and det["max_abs_difference"] == 0.0
    assert det["case_index"] == len(result["hidden"]) - 1 and len(det["raw_seconds"]) == 2
    # workloads: the scored size plus small and large, raw samples of both, stats, speedup, geometric mean
    names = [w["name"] for w in result["workloads"]]
    assert names[0] == "timed" and set(names) == {"timed", "small", "large"}
    timed = result["workloads"][0]
    assert timed["scored"] and timed["speedup"] == pytest.approx(result["speedup"])
    assert timed["candidate_samples_seconds"] == [r["candidate_seconds"] for r in result["timed"]["reps"]]
    for w in result["workloads"]:
        assert w["correct"] and len(w["baseline_samples_seconds"]) == len(w["candidate_samples_seconds"]) == 2
        assert w["baseline_stats"]["median"] == pytest.approx(np.median(w["baseline_samples_seconds"]))
        assert w["timer"].startswith("time.perf_counter") and w["candidate_max_abs_error"] is not None
    large = next(w for w in result["workloads"] if w["name"] == "large")
    assert large["sizes"] == {"nx": 56, "ny": 56, "nz": 56, "steps": 8}
    speedups = [w["speedup"] for w in result["workloads"]]
    assert result["geometric_mean_speedup"] == pytest.approx(float(np.exp(np.mean(np.log(speedups)))))
    # per repetition: error profiles of both, and candidate-vs-baseline bits
    rep = result["timed"]["reps"][0]
    assert rep["candidate_vs_baseline"]["bitwise_identical"] and "candidate_errors" in rep and "baseline_errors" in rep
    # times, environment, evaluator
    assert result["candidate_build_seconds"] > 0 and result["baseline_build_seconds"] > 0
    assert result["build_seconds"] == pytest.approx(result["candidate_build_seconds"] + result["baseline_build_seconds"])
    assert result["end_to_end_seconds"] > result["measurement_seconds"] > 0
    assert result["environment"]["cpu_model"] and result["environment"]["compiler_path"]
    assert len(result["evaluator"]["judge_code_sha256"]) == 64 and len(result["evaluator"]["task_sha256"]) == 64


# A candidate whose output changes from call to call (a stand-in for a race):
# each call nudges one interior cell by a few ulps, well inside tolerance.
NONDETERMINISTIC = lambda text: text.replace("void gray_scott_3d(", "static int akol_calls = 0;\nstatic void honest(", 1) + """
void gray_scott_3d(const double* u_in, const double* v_in, double* u_out, double* v_out,
                   long long nx, long long ny, long long nz, long long steps,
                   double Du, double Dv, double F, double k, double dt, double dx) {
    honest(u_in, v_in, u_out, v_out, nx, ny, nz, steps, Du, Dv, F, k, dt, dx);
    akol_calls++;
    long long c = 1 + nx * (1 + ny * 1);
    u_out[c] = u_out[c] * (1.0 + 1e-15 * akol_calls);
}
"""


def test_determinism_check_catches_call_to_call_differences(tasks_root, tmp_path):
    result = evaluate(tasks_root, tmp_path, "gs3d", "cpu-cpp", NONDETERMINISTIC)
    assert result["correct"]  # inside tolerance: the verdict is untouched
    det = result["determinism"]
    assert det["checked"] and not det["bitwise_identical"]
    assert det["repeat_vs_repeat"]["differing_elements"] == 1 and det["max_abs_difference"] > 0


def test_wrong_candidate_keeps_its_error_profile_and_no_timing(tasks_root, tmp_path):
    result = evaluate(tasks_root, tmp_path, "gs3d", "cpu-cpp", lambda t: t.replace("+ F * (1.0 - u)", "- F * (1.0 - u)"))
    assert not result["correct"] and "timed" not in result and "workloads" not in result
    for row in result["hidden"]:
        assert row["errors"]["outputs"]["U_out"]["outside_tolerance_count"] > 0
        assert row["errors"]["max_tolerance_ratio"] > 1.0 and row["baseline_errors"]["max_tolerance_ratio"] < 1.0
        assert row["candidate_over_baseline_relative_l2"] > 1e3
    assert result["determinism"]["checked"]  # the process is alive: still checked


def test_feedback_text_ignores_every_measurement(tasks_root, tmp_path):
    task = load_task("gs3d", tasks_root)
    result = evaluate(tasks_root, tmp_path, "gs3d", "cpu-cpp")
    extra = ("workloads", "determinism", "environment", "evaluator", "geometric_mean_speedup",
             "geometric_mean_speedup_correct_workloads", "measurement_seconds", "end_to_end_seconds", "timer",
             "candidate_build_seconds", "baseline_build_seconds")
    stripped = {k: v for k, v in result.items() if k not in extra}
    for kind in ("run", "submit"):
        assert feedback(kind, 1, 5, result, task) == feedback(kind, 1, 5, stripped, task)
    text = feedback("submit", 1, 5, result, task)
    assert "workload" not in text and "determin" not in text


# --------------------------------------------------- whole trial records

def test_trial_records_steps_curves_and_first_correct(fake_trial):
    script = ["cat kernel.cpp", "./bench check", "./bench run", "./bench submit", "./bench status"]
    trial_dir = fake_trial("gs3d", "cpu-cpp", script)
    record = json.loads((trial_dir / "trial.json").read_text())
    steps = record["per_step"]
    assert [s["category"] for s in steps] == ["read", "judge-check", "judge-run", "judge-submit", "judge-status"]
    assert all(s["wall_seconds"] >= s["exec_seconds"] >= 0 for s in steps)
    assert steps[2]["judge_evaluation_seconds"] > 0 and steps[0]["judge_evaluation_seconds"] == 0
    assert set(steps[0]["tokens"]) == {"input", "output", "reasoning", "cache_read", "cache_write"}
    progress = record["progress"]
    assert progress["first_correct_judged"]["kind"] == "run" and progress["first_correct_judged"]["agent_step"] == 3
    assert progress["first_correct_submission"]["agent_step"] == 4 and progress["first_correct_iteration"] == 1
    assert len(progress["best_so_far_by_step"]) == len(script)
    assert record["runs"][0]["agent_step"] == 3 and record["submissions"][0]["agent_step"] == 4
    assert record["submissions"][0]["determinism_bitwise_identical"] is True
    assert record["prompt"] == (trial_dir / "prompt.md").read_text() and len(record["prompt_sha256"]) == 64
    assert record["environment"]["cpu_model"] and record["evaluator"]["task_sha256"]
    assert record["final_workspace_code_features"]["diff_vs_starter"]["lines_changed"] == 0
    assert record["evaluation_seconds"] > record["measurement_seconds"] > 0 and record["agent_seconds"] > 0
    assert "reasoning" in record["tokens"]
    stored = json.loads((trial_dir / "judge" / "submissions" / "01" / "result.json").read_text())
    assert stored["result_sha256"] == result_digest(stored) == record["submissions"][0]["result_sha256"]
    assert stored["code_features"]["counts"]["for_loop"] > 0 and stored["request"]["agent_step"] == 4
    events = [json.loads(line) for line in (trial_dir / "judge" / "events.jsonl").read_text().splitlines()]
    assert all("measurement_seconds" in e for e in events if e["event"] in ("run", "submit"))


def test_mini_agent_records_tokens_cost_and_final_response_per_step(tasks_root, tmp_path):
    def turn(command, text=""):
        usage = {"input": 100, "output": 20, "reasoning": 7, "cache_read": 5, "cache_write": 0}
        return {"role": "assistant", "content": text, "extra": {"actions": [{"command": command}], "cost": 0.02, "usage": usage}}

    turns = [turn("./bench check"), turn("./bench submit"),
             turn("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", text="Done: the baseline is my answer.")]
    folder = run_trial(task_id="gs3d", track_name="cpu-cpp", agent="mini", model="scripted", study="test", replicate=1,
                       budgets=Budgets(steps=10, max_usd=5.0, wall_seconds=600), mini_model=DeterministicModel(outputs=turns),
                       tasks_root=tasks_root, trials_root=tmp_path / "trials")
    record = json.loads((folder / "trial.json").read_text())
    steps = record["per_step"]
    assert [s["step"] for s in steps] == [1, 2, 3] and [s["category"] for s in steps] == ["judge-check", "judge-submit", "other"]
    assert all(s["tokens"]["reasoning"] == 7 and s["cost_usd"] == pytest.approx(0.02) for s in steps)
    assert record["tokens"]["reasoning"] == 21
    assert record["final_response"] == "Done: the baseline is my answer."
    first = record["progress"]["first_correct_submission"]
    assert first["agent_step"] == 2 and first["cost_usd"] == pytest.approx(0.04) and first["tokens"] == 2 * 125


# ------------------------------------- compaction and the output limit (fixes)

def test_strip_thinking_removes_signed_blocks_and_keeps_the_originals():
    from akolbench.agents.mini import strip_thinking

    signed = {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm", "signature": "SIG"},
                                               {"type": "text", "text": "running it"}],
              "thinking_blocks": [{"type": "thinking", "thinking": "hmm", "signature": "SIG"}],
              "reasoning_content": "hmm", "provider_specific_fields": {"thinking_blocks": ["SIG"]},
              "tool_calls": [{"id": "t1"}], "extra": {"actions": [{"command": "ls"}]}}
    plain = {"role": "assistant", "content": "no thinking", "tool_calls": [{"id": "t2"}]}
    tool = {"role": "tool", "content": "out", "tool_call_id": "t1"}
    out, stripped = strip_thinking([signed, tool, plain])
    assert stripped == 1 and out[1] is tool and out[2] is plain
    assert "SIG" not in json.dumps(out) and "hmm" not in json.dumps(out)
    assert out[0]["content"] == [{"type": "text", "text": "running it"}] and out[0]["tool_calls"] == [{"id": "t1"}]
    assert "thinking_blocks" in signed and signed["content"][0]["type"] == "thinking"  # the record keeps it


def test_compaction_strips_thinking_from_kept_turns(tasks_root, tmp_path, monkeypatch):
    import litellm

    sent = []

    def fake_completion(**kwargs):
        message = types.SimpleNamespace(content="SUMMARY.")
        usage = types.SimpleNamespace(prompt_tokens=50, completion_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)], usage=usage, model="scripted")

    class Recording(DeterministicModel):
        def query(self, messages, **kwargs):
            sent.append(json.loads(json.dumps(messages, default=str)))
            return super().query(messages, **kwargs)

    monkeypatch.setattr(litellm, "completion", fake_completion)

    def turn(i, prompt_tokens):
        usage = {"input": prompt_tokens, "output": 10, "cache_read": 0, "cache_write": 0}
        return {"role": "assistant", "content": f"step {i}",
                "thinking_blocks": [{"type": "thinking", "thinking": f"think {i}", "signature": f"SIG{i}"}],
                "extra": {"actions": [{"command": f"echo {i}"}], "cost": 0.0, "usage": usage}}

    turns = [turn(i, 100 if i < 5 else 9000) for i in range(1, 7)]
    folder = run_trial(task_id="gs3d", track_name="cpu-cpp", agent="mini", model="scripted", study="test", replicate=1,
                       budgets=Budgets(steps=6, max_usd=5.0, wall_seconds=600, compact_at_tokens=5000),
                       mini_model=Recording(outputs=turns), tasks_root=tasks_root, trials_root=tmp_path / "trials")
    record = json.loads((folder / "trial.json").read_text())
    event = record["compactions"][0]
    assert event["after_step"] == 5 and event["thinking_stripped_from_kept_messages"] == 3
    after = sent[5]  # the request for step 6, the first after the compaction
    assert not any("SIG" in json.dumps(m) for m in after if m.get("role") == "assistant")
    trajectory = json.loads((folder / "trajectory.json").read_text())
    assert "SIG4" in json.dumps(trajectory["messages"])  # the full record keeps every thinking block


def test_output_limit_default_and_cut_off_message():
    from jinja2 import StrictUndefined, Template

    from akolbench.agents.mini import FORMAT_ERROR_TEMPLATE
    from akolbench.cli import main  # noqa: F401  (the parser is built inside main)

    assert Budgets(steps=1, max_usd=1.0, wall_seconds=1.0).max_output_tokens == 32000
    import akolbench.cli as cli
    assert "default=32000" in Path(cli.__file__).read_text()
    render = lambda **kw: Template(FORMAT_ERROR_TEMPLATE, undefined=StrictUndefined).render(error="E", **kw)  # noqa: E731
    assert "cut off at the output limit" in render(finish_reason="length")
    assert "cut off" not in render(finish_reason="stop") and "cut off" not in render()
