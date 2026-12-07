"""Export one compact row per agent session from the raw trial records.

The raw records (trials/<study>/<session>/trial.json, with every step, code version
and timing sample) are about 100 MB and stay off the repository. This script keeps
what the tables need, so `make_tables.py` runs from `sessions.jsonl` alone.

Usage (needs the raw records of the studies you name):
    python3 export_sessions.py <study name>=<trials dir> [...]
    e.g. python3 export_sessions.py screen5=../harness/trials/screen5-cpu
Merges into sessions.jsonl next to this file: rows of the named studies are
replaced, rows of every other study are kept.

    python3 export_sessions.py --peaks <machine file>
recomputes the SOL fields of every session with one machine's measured peaks
(see `apply_peaks`). An export resets the named studies to the peaks their
sessions used, so run --peaks again after every export.

Re-timed results. When `akol final-batch <trials dir>` has been run, each
session folder holds a final.json (the batch row of that session) and the
trials dir a final_batch.json (the batch's settings). A session with a
final.json gets one extra field, `retimed` (see `retimed_row`); a session
without one is exported exactly as before, with no `retimed` key.

Provenance. `akol final-batch` writes each final.json before it replaces
final_batch.json, so a rerun that stops part way leaves final.json files of
the new run next to the settings (date, repetitions) of the old one. A
final.json is used only if it equals, field for field, the row for the same
trial in final_batch.json["trials"]. Otherwise the session gets
`retimed_provenance_mismatch` (the reason) instead of `retimed`, a warning is
printed, and the tables show it as not re-timed.

Times and speed of light (5 Dec). Each judged version also gets `regimes`: per
scored regime, the candidate's and the starter's median time and the
speed-of-light (SOL) fraction, read from the version's own result.json
(<session>/judge/runs|submissions/NN/result.json). The SOL time is RECOMPUTED
here with the corrected formulas of EXPERIMENT_DESIGN.md section 4.3 (compulsory
bytes over the whole timed call: every input read once, every output written
once; flop weights div = 4, sqrt = 4, exp/log/pow = 8), from the sizes the
record holds and the peaks the session used (result.json
environment.calibration). The value the session saw is kept as
`sol_seconds_recorded` / `sol_fraction_recorded`. Only P5 and P7 had wrong
formulas (the matrix counted once per product or solve, and no division
weight in P7); the other tasks keep their recorded values. A session folder
without judge records (as in the test fixtures) is exported without
`regimes`. Each session also gets its tokens, prices, active time and the
first correct judged version (`first_correct`).
"""
import json
import sys
from pathlib import Path


# Speed-of-light formulas per task version, whole timed call (EXPERIMENT_DESIGN.md
# section 4.3). "new" = corrected 5 Dec (the current task.yaml for the versions
# still in use; harness/tests/test_results_sol.py checks they agree); "old" =
# what the session's judge used, kept only to check that the sizes recovered
# from the record reproduce the recorded work exactly.
#   p5 "fmt": screens 2-4 (outputs y and fmt, 16 bytes per block).
#   p5 "s":   screen 1 (outputs y and s, one float64 per stored entry).
#   p7 "chained": screens 2-4 (R solves; z read, xs and x written).
#   p7 "single":  screen 1 (one solve; b read, x written).
SOL = {
    ("p5-mpspmv", "fmt"): {
        "flops": "2 * entries * R + 3 * n * (R - 1)",
        "bytes": "8 * entries + 20 * nblocks + 8 * (nbr + 1) + 16 * n * R",
        "old_flops": "2 * entries * R",
        "old_bytes": "(8 * entries + 4 * nblocks + 16 * n) * R + 16 * nblocks"},
    ("p5-mpspmv", "s"): {
        "flops": "2 * entries * R + 3 * n * (R - 1)",
        "bytes": "16 * entries + 4 * nblocks + 8 * (nbr + 1) + 16 * n * R",
        "old_flops": "2 * entries * R",
        "old_bytes": "(8 * entries + 4 * nblocks + 16 * n) * R + 16 * entries"},
    ("p7-sptrsv", "chained"): {
        "flops": "(2 * (nnz - nrows) + 4 * nrows + 4 * ((nrows + 3) // 4)) * R - 2 * ((nrows + 3) // 4)",
        "bytes": "12 * nnz + 8 * (nrows + 1) + 16 * nrows + 16 * ((nrows + 3) // 4) * R",
        "old_flops": "2 * nnz * R",
        "old_bytes": "(12 * nnz + 8 * (nrows + 1) + 16 * nrows) * R"},
    ("p7-sptrsv", "single"): {
        "flops": "2 * (nnz - nrows) + 4 * nrows",
        "bytes": "12 * nnz + 8 * (nrows + 1) + 16 * nrows",
        "old_flops": "2 * nnz * R",
        "old_bytes": "(12 * nnz + 8 * (nrows + 1) + 16 * nrows) * R"},
}


def formula(expr, variables):
    # The formulas above are constants of this file; names are sizes only.
    return float(eval(expr, {"__builtins__": {}}, dict(variables)))


def task_version(task, result):
    # Which version of the task the record was judged on, from its output names.
    for h in result.get("hidden") or []:
        outs = set(((h.get("errors") or {}).get("outputs") or {}))
        if outs:
            if task == "p5-mpspmv":
                return "fmt" if "fmt" in outs else "s"
            if task == "p7-sptrsv":
                return "chained" if "xs" in outs else "single"
    return None


def corrected_work(task, version, sizes, old_work):
    """Corrected flops and bytes of one timed call, or None for a task whose
    formula did not change. The dimensions the record does not hold for every
    regime (P5 stored entries, P7 nnz) are recovered from the recorded flop
    count, and the recorded byte count is then reproduced as a check."""
    f = SOL.get((task, version))
    if f is None or not old_work:
        return None
    v = {k: float(x) for k, x in sizes.items()}
    v.setdefault("R", 1.0)
    if task == "p5-mpspmv":
        v["entries"] = old_work["flops"] / (2 * v["R"])
        v["nblocks"] = v["entries"] / 64
        v["n"] = 8 * v["nbr"]
    else:
        v["nnz"] = old_work["flops"] / (2 * v["R"])
    for key in ("flops", "bytes"):
        if abs(formula(f["old_" + key], v) - old_work[key]) > 1e-9 * max(1.0, old_work[key]):
            raise SystemExit(f"{task} ({version}): sizes {sizes} do not reproduce the recorded {key} {old_work[key]}")
    return {"flops": formula(f["flops"], v), "bytes": formula(f["bytes"], v)}


def regime_rows(task, result):
    """Per scored regime of one judged version: median times and SOL, corrected and recorded."""
    cal = (result.get("environment") or {}).get("calibration") or {}
    version = task_version(task, result)
    work = {w.get("name"): w for w in result.get("workloads") or []}
    rows = (result.get("regimes") or {}).get("rows")
    if not rows:  # a task timed on one call only
        rows = [{"name": "timed", "sizes": (result.get("timed") or {}).get("sizes"),
                 "candidate_median_seconds": result.get("candidate_seconds"),
                 "baseline_median_seconds": result.get("baseline_seconds"),
                 "sol_fraction": result.get("sol_fraction")}]
        work.setdefault("timed", {"sol_seconds": result.get("sol_seconds"), "work": result.get("work")})
    out = []
    for r in rows:
        w = work.get(r.get("name")) or {}
        cand = r.get("candidate_median_seconds")
        new = corrected_work(task, version, r.get("sizes") or w.get("sizes") or {}, w.get("work"))
        if new is not None and cal.get("flops_per_second") and cal.get("bytes_per_second"):
            fs, bs = new["flops"] / cal["flops_per_second"], new["bytes"] / cal["bytes_per_second"]
            sol, bound = max(fs, bs), ("flops" if fs >= bs else "bytes")
        else:  # formula unchanged (P6 and the twin tasks): the recorded value is the corrected one
            new, sol, bound = w.get("work"), w.get("sol_seconds"), None
        out.append({"name": r.get("name"), "correct": r.get("correct"),
                    "candidate_median_s": cand, "baseline_median_s": r.get("baseline_median_seconds"),
                    "sol_s": sol, "sol_fraction": sol / cand if sol and cand else None, "sol_bound": bound,
                    "flops": (new or {}).get("flops"), "bytes": (new or {}).get("bytes"),
                    "sol_s_recorded": w.get("sol_seconds"), "sol_fraction_recorded": r.get("sol_fraction")})
    return out


def provenance_problem(final, batch, trial_id):
    # None when final.json is the row final_batch.json holds for this trial; else why not.
    if batch is None:
        return "final.json without final_batch.json"
    rows = [r for r in batch.get("trials") or [] if r.get("trial_id") == trial_id]
    if len(rows) != 1:
        return f"final_batch.json has {len(rows)} rows for trial {trial_id}"
    if rows[0] != final:
        return "final.json differs from its row in final_batch.json (an interrupted or partial batch rerun?)"
    return None


def judged_row(j, task=None, folder=None):
    # One judged version (a `run` or a `submit`): correct or not, and its speedups;
    # with its result.json, also per-regime times and SOL fractions (`regimes`).
    row = {"kind": j.get("kind"), "agent_step": j.get("agent_step"), "elapsed_s": j.get("elapsed"),
           "correct": bool(j.get("correct")), "hidden_passed": j.get("hidden_passed"),
           "hidden_total": j.get("hidden_total"), "lines_changed": j.get("lines_changed"),
           "deterministic": j.get("determinism_bitwise_identical"), "score": j.get("score"),
           "speedup": j.get("speedup"), "regime_speedups": j.get("regime_speedups")}
    if folder is not None and j.get("number") is not None:
        kind = "runs" if j.get("kind") == "run" else "submissions"
        f = Path(folder) / "judge" / kind / f"{int(j['number']):02d}" / "result.json"
        if f.exists():
            row["number"] = j["number"]
            row["regimes"] = regime_rows(task, json.load(open(f)))
    return row


def first_correct(t, judged):
    # The first judged version (run or submit) that passed the hidden check: its
    # step, wall seconds since the session started, and the dollars spent up to
    # and including that step (from per_step; None when per_step is missing).
    j = next((j for j in judged if j.get("correct")), None)
    if j is None:
        return None
    steps = t.get("per_step") or []
    cost = sum(s.get("cost_usd") or 0.0 for s in steps if (s.get("step") or 0) <= (j.get("agent_step") or 0)) if steps else None
    return {"kind": j.get("kind"), "number": j.get("number"), "agent_step": j.get("agent_step"),
            "elapsed_s": j.get("elapsed"), "cost_usd": cost}


def retimed_row(final, batch, t):
    # The batch row of one session (final.json), reduced to what the tables need.
    # `status`: ok | failed | infrastructure_error | not_timed (final_batch.py).
    # The batch picks the submission by its in-session score and re-times it;
    # `in_session_regime_speedups` are that same submission's in-session values,
    # so the two can be compared directly.
    if final.get("trial_id") != t.get("trial_id"):
        raise SystemExit(f"final.json is for {final.get('trial_id')}, trial.json for {t.get('trial_id')}")
    number = final.get("selected_submission")
    picked = next((s for s in t.get("submissions") or [] if s.get("number") == number), {}) if number is not None else {}
    return {
        "status": final.get("status"),
        "selected_submission": number,
        "fell_back": final.get("fell_back"),
        "regime_speedups": final.get("batch_regime_speedups"),
        "regime_geometric_mean_speedup": final.get("batch_regime_geometric_mean_speedup"),
        "regime_min_speedup": final.get("batch_regime_min_speedup"),
        # one-call tasks only; null for a task scored on regimes (regime 1 is in regime_speedups)
        "speedup": final.get("batch_speedup"),
        "score": final.get("score"),
        "in_session_regime_speedups": picked.get("regime_speedups"),
        "note": final.get("note"),
        "batch_when": (batch or {}).get("when"),
        "batch_repetitions": ((batch or {}).get("repetitions") or {}).get(t["task"]),
    }


def session(study, t, folder=None):
    runs = [dict(j, kind="run") for j in t.get("runs") or []]
    subs = [dict(j, kind="submit") for j in t.get("submissions") or []]
    judged = sorted(runs + subs, key=lambda j: j.get("elapsed") or 0)
    return {
        "study": study,
        "task": t["task"],
        "role": t.get("role"),  # textbook | novel (twin) in the signal test; None for P5-P7
        "model": t["model_requested"].split("claude-")[-1],
        "replicate": t["replicate"],
        "steps": t["steps"],
        "cost_usd": t.get("cost_usd") or 0.0,
        "termination": t.get("termination"),
        "censored": t.get("censored"),
        "infrastructure_error": t.get("infrastructure_error"),
        "in_session_score": t.get("in_session_score"),
        "judged": [judged_row(j, t["task"], folder) for j in judged],
        "tokens": t.get("tokens"),  # input, output, cache_read, cache_write, reasoning (whole session)
        "prices_usd_per_million_tokens": t.get("prices_usd_per_million_tokens"),
        "agent_seconds": t.get("agent_seconds"),
        "active_seconds": t.get("active_seconds"),
        "flags": t.get("flags"),
        "first_correct": first_correct(t, judged),
    }


def apply_peaks(machine_file):
    """Recompute every regime's SOL in sessions.jsonl with the peaks of one machine file.

    Why (6 Dec): the sessions used the 3 Dec calibration, taken before a change
    to the calibration loops; the 5 Dec recalibration of the same laptop has the
    same bandwidth but a 16% lower flop rate (OPEN_WORK item 7). EXPERIMENT_DESIGN.md
    section 4.3 asks for the machine's measured peaks, so the tables use the
    corrected ones. Each regime row already holds its flops and bytes, so no raw
    record is needed. `sol_*_recorded` (what the session saw) is left unchanged;
    each session gets `sol_peaks` saying which peaks its SOL now uses.
    """
    cal = json.load(open(machine_file))
    cal = cal.get("calibration", cal)
    fp, bw = float(cal["flops_per_second"]), float(cal["bytes_per_second"])
    out = Path(__file__).with_name("sessions.jsonl")
    rows, changed = [json.loads(l) for l in open(out)], 0
    for s in rows:
        touched = False
        for j in s.get("judged") or []:
            for r in j.get("regimes") or []:
                if not r.get("flops") or not r.get("bytes"):
                    continue
                fs, bs = r["flops"] / fp, r["bytes"] / bw
                r["sol_s"], r["sol_bound"] = max(fs, bs), ("flops" if fs >= bs else "bytes")
                cand = r.get("candidate_median_s")
                r["sol_fraction"] = r["sol_s"] / cand if cand else None
                touched = True
        if touched:
            s["sol_peaks"] = {"flops_per_second": fp, "bytes_per_second": bw,
                              "measured_at": cal.get("measured_at")}  # no host name: it is personal
            changed += 1
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"SOL recomputed with {fp / 1e9:.1f} GFLOP/s and {bw / 1e9:.1f} GB/s for {changed} sessions; {out}")


def main(args):
    if args[:1] == ["--peaks"]:
        return apply_peaks(args[1])
    out = Path(__file__).with_name("sessions.jsonl")
    named = {a.split("=", 1)[0] for a in args}
    kept = [json.loads(l) for l in open(out)] if out.exists() else []
    kept = [r for r in kept if r["study"] not in named]
    rows = []
    retimed = mismatched = 0
    for a in args:
        study, d = a.split("=", 1)
        batch_file = Path(d) / "final_batch.json"
        batch = json.load(open(batch_file)) if batch_file.exists() else None
        for f in sorted(Path(d).glob("*/trial.json")):
            t = json.load(open(f))
            row = session(study, t, f.parent)
            if (f.parent / "final.json").exists():
                final = json.load(open(f.parent / "final.json"))
                problem = provenance_problem(final, batch, t.get("trial_id"))
                if problem:
                    row["retimed_provenance_mismatch"] = problem
                    mismatched += 1
                    print(f"warning: {f.parent.name}: not exported as re-timed: {problem}", file=sys.stderr)
                else:
                    row["retimed"] = retimed_row(final, batch, t)
                    retimed += 1
            rows.append(row)
    out.write_text("".join(json.dumps(r) + "\n" for r in kept + rows))
    print(f"kept {len(kept)} sessions of other studies, wrote {len(rows)} new ({retimed} with re-timed results"
          + (f", {mismatched} re-timed with a provenance mismatch, not used" if mismatched else "") + f"); {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
