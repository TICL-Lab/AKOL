"""Export one compact row per agent session from the raw trial records.

The raw records (trials/<study>/<session>/trial.json, with every step, code version
and timing sample) are about 100 MB and stay off the repository. This script keeps
what the tables need, so `make_tables.py` runs from `sessions.jsonl` alone.

Usage (needs the raw records of the studies you name):
    python3 export_sessions.py <study name>=<trials dir> [...]
    e.g. python3 export_sessions.py screen5=../harness/trials/screen5-cpu
Merges into sessions.jsonl next to this file: rows of the named studies are
replaced, rows of every other study are kept.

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
"""
import json
import sys
from pathlib import Path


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


def judged_row(j):
    # One judged version (a `run` or a `submit`): correct or not, and its speedups.
    return {"kind": j.get("kind"), "agent_step": j.get("agent_step"), "elapsed_s": j.get("elapsed"),
            "correct": bool(j.get("correct")), "hidden_passed": j.get("hidden_passed"),
            "hidden_total": j.get("hidden_total"), "lines_changed": j.get("lines_changed"),
            "deterministic": j.get("determinism_bitwise_identical"), "score": j.get("score"),
            "speedup": j.get("speedup"), "regime_speedups": j.get("regime_speedups")}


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


def session(study, t):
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
        "judged": [judged_row(j) for j in judged],
    }


def main(args):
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
            row = session(study, t)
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
