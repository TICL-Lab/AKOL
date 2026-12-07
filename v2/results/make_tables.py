"""Write every result table to TABLES.md, from sessions.jsonl and recall/ in this folder.

Usage: python3 make_tables.py
sessions.jsonl is produced from the raw trial records by export_sessions.py.
"""
import glob, json, math, random, statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SESSIONS = [json.loads(l) for l in open(HERE / "sessions.jsonl")]
# Which peaks the SOL fields use: the session's own (as exported), or one machine file applied
# afterwards by `export_sessions.py --peaks` (each session then carries `sol_peaks`).
_PEAKS = {(p["flops_per_second"], p["bytes_per_second"], p.get("measured_at"))
          for p in (s.get("sol_peaks") for s in SESSIONS) if p}
if len(_PEAKS) == 1 and all(s.get("sol_peaks") for s in SESSIONS if any(j.get("regimes") for j in s.get("judged") or [])):
    _fp, _bw, _when = next(iter(_PEAKS))
    PEAKS_TEXT = (f"the laptop's peaks as re-measured by `akol calibrate` ({_fp / 1e9:.0f} GFLOP/s, {_bw / 1e9:.1f} GB/s, "
                  f"{(_when or '')[:10]}), not the older values the sessions saw (kept as `sol_*_recorded`)")
    GLOSSARY_PEAKS = "peaks: " + PEAKS_TEXT
else:
    PEAKS_TEXT = "the peaks the session used"
    GLOSSARY_PEAKS = "peaks measured on this laptop by `akol calibrate` (3 Dec)"
MODELS = ["haiku-5-5", "sonnet-5-5", "opus-5-5"]
MNAME = {"haiku-5-5": "Haiku 5.5", "sonnet-5-5": "Sonnet 5.5", "opus-5-5": "Opus 5.5"}
TASKNAME = {"p5-mpspmv": "P5 (mixed-precision matrix-vector product)", "p6-deposit": "P6 (charge deposition)", "p7-sptrsv": "P7 (sparse triangular solve)"}
REGIMES_NEW = {"p5-mpspmv": ["decay", "uniform", "loud", "tight", "decay_r1"],
               "p6-deposit": ["clouds", "uniform", "dense", "sorted", "sparse"],
               "p7-sptrsv": ["wide", "hubs", "mesh", "chain", "wide_r1"]}
REGIMES_OLD = {"p5-mpspmv": ["decay", "uniform", "loud", "tight"],
               "p6-deposit": ["clouds", "uniform", "dense", "sorted", "sparse"],
               "p7-sptrsv": ["mesh", "chain", "wide", "hubs"]}

SCREENS = [
    dict(key="1", title="Screen 1: first versions of the three tasks", study="screen1", steps=40,
         when="4 Dec, 02:24-06:04", regimes=REGIMES_OLD,
         note="Task versions as first built. P5 (mixed-precision matrix-vector product) had R = 32 chained products per call in its timed regimes, and the agent exported one float64 per stored entry. P7 (sparse triangular solve) had a fixed dependency structure and one solve per call."),
    dict(key="2", title="Screen 2: fixed versions after the first task review", study="screen2", steps=40,
         when="4 Dec, 06:09-08:47", regimes=REGIMES_NEW,
         note="P5 (mixed-precision matrix-vector product): matrix larger than the cache, 32 chained products, and a scored regime with a single product (decay_r1), where compressing the matrix cannot pay. P7 (sparse triangular solve): R chained solves per call; each solve's right-hand side depends on the previous solve on the SAME row, which let agents pipeline several solves through one pass (a design hole, closed before screen 3)."),
    dict(key="3", title="Screen 3: P7 (sparse triangular solve) with the pipelining hole closed", study="screen3", steps=40,
         when="4 Dec, 08:48-09:50", regimes=REGIMES_NEW,
         note="Each solve now takes its sign from the mirrored row of the previous solve, so solve k must wait for solve k-1. Our expert solution's regime score is 2.69 (measured while the task was built, machine loaded)."),
    dict(key="4", title="Screen 4: P5 (mixed-precision matrix-vector product) and P7 (sparse triangular solve) again, on the corrected harness", study="screen4", steps=60,
         when="4 Dec, 14:07-20:00", regimes=REGIMES_NEW,
         note="Same task versions as screen 2 for the matrix-vector product (P5) and screen 3 for the triangular solve (P7); harness with all review fixes; 60 steps instead of 40."),
]


def gm(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))


def mann_whitney_p(a, b):
    """Exact two-sided Mann-Whitney p-value (no ties expected at 2 decimals of a speedup).
    Enumerates every split of the pooled values, so it is exact for the small groups here."""
    from itertools import combinations
    pooled = a + b
    def u(x):  # count of pairs where a value of x beats a value of the rest
        rest = list(pooled)
        for v in x:
            rest.remove(v)
        return sum((xi > yi) + 0.5 * (xi == yi) for xi in x for yi in rest)
    u_obs = u(a)
    mean = len(a) * len(b) / 2
    splits = [u(list(c)) for c in combinations(pooled, len(a))]
    return sum(abs(s - mean) >= abs(u_obs - mean) - 1e-9 for s in splits) / len(splits)


def load(study):
    # One row per session: the best correct submission, chosen by the geometric mean of its regime speedups.
    rows = []
    for t in (s for s in SESSIONS if s["study"] == study):
        subs = [j for j in t["judged"] if j["kind"] == "submit"]
        ok = [s for s in subs if s["correct"]]
        best = max(ok, key=lambda s: gm(s["regime_speedups"]) if s.get("regime_speedups") else s.get("speedup") or 0) if ok else None
        r = best.get("regime_speedups") if best else None
        rows.append(dict(task=t["task"], model=t["model"], rep=t["replicate"],
                         steps=t["steps"], cost=t["cost_usd"], term=t["termination"],
                         nsub=len(subs), nok=len(ok), regimes=r, gm=gm(r) if r else None,
                         best=best, session=t))
    return rows


def holm(ps):
    """Holm step-down adjusted p-values, in the order given."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def boot_ci(xs, resamples=10000, seed=0):
    """95% percentile bootstrap interval of the median (fixed seed, so TABLES.md is reproducible)."""
    if len(xs) < 2:
        return None
    rng = random.Random(seed)
    meds = sorted(statistics.median(rng.choices(xs, k=len(xs))) for _ in range(resamples))
    return meds[int(0.025 * resamples)], meds[int(0.975 * resamples) - 1]


def med_ci(xs, f="{:.2f}"):
    if not xs:
        return "–"
    ci = boot_ci(xs)
    return f.format(statistics.median(xs)) + (f" [{f.format(ci[0])}, {f.format(ci[1])}]" if ci else "") + f" (n={len(xs)})"


def sign_flip_p(diffs):
    """Exact two-sided permutation p of sum(diffs) = 0, swapping the two models' labels
    within each block independently (2^blocks equally likely sign patterns)."""
    from itertools import product
    obs = abs(sum(diffs))
    pats = list(product((1, -1), repeat=len(diffs)))
    return sum(abs(sum(s * d for s, d in zip(p, diffs))) >= obs - 1e-12 for p in pats) / len(pats)


def harness_score(r):
    # The design's trial score (EXPERIMENT_DESIGN.md section 10): max(1, regime score); a fail is 1.
    return max(1.0, r["gm"]) if r["gm"] else 1.0


def best_regimes(r):
    """Per-regime rows (times, SOL) of the session's best correct submission, if exported."""
    rs = (r.get("best") or {}).get("regimes") or []
    return [x for x in rs if x.get("candidate_median_s") and x.get("correct") is not False]


def fmt(x):
    return f"{x:.2f}"


out = []
w = out.append


def retimed_tables(sc):
    """Re-timed tables of one screen (`retimed` rows from export_sessions.py); nothing when none exist."""
    k = sc["key"]
    ses = [s for s in SESSIONS if s["study"] == sc["study"] and s.get("retimed")]
    if not ses:
        return
    for j, task in enumerate(sorted({s["task"] for s in ses}), start=1):
        tr = sorted((s for s in ses if s["task"] == task), key=lambda s: (MODELS.index(s["model"]), s["replicate"]))
        # Batch date and repetitions of THIS task's rows (review Astra 4 Dec, #5: a batch
        # may use a different repetition count per task).
        when = sorted({s["retimed"].get("batch_when") or "?" for s in tr})
        reps = sorted({str(s["retimed"].get("batch_repetitions") or "?") for s in tr})
        # Regime count: from the batch, else from the session, else the screen's list (every row may lack a time).
        nreg = max((len(s["retimed"].get(key) or []) for key in ("regime_speedups", "in_session_regime_speedups") for s in tr),
                   default=0) or len(sc["regimes"][task])
        names = sc["regimes"][task][:nreg]
        w(f"**Table {k}.T{j}. {TASKNAME[task]}: re-timed speedup over the starter in each regime, per session.** "
          f"From `akol final-batch` ({', '.join(when)}; {', '.join(reps)} repetitions per job), not from the session. "
          "Submission = the one the batch re-timed: the session's best correct submission by in-session score, "
          "or, marked *fallback*, a lower-ranked one, used because every better one failed the batch's correctness check. "
          "Status: ok = re-timed; failed = no correct submission (counted as 1.00); infrastructure error = no valid time (left out of the median). "
          "Last column: the same submission's in-session regime score.")
        w("")
        w("| Model | Session | Status | Submission | " + " | ".join(names) + " | Regime score, re-timed | Min, re-timed | Regime score, in session |")
        w("|---|---|---|---|" + "---|" * nreg + "---|---|---|")
        for s in tr:
            r = s["retimed"]
            sp = r.get("regime_speedups")
            ins = r.get("in_session_regime_speedups")
            status = (r.get("status") or "?").replace("_", " ")
            sub = str(r["selected_submission"]) if r.get("selected_submission") is not None else "–"
            if r.get("selected_submission") is not None and (r.get("fell_back") or 0) > 0:
                sub += f" (fallback, rank {r['fell_back'] + 1})"
            head = f"| {MNAME[s['model']]} | {s['replicate']} | {status} | {sub} | "
            if sp and all(isinstance(x, (int, float)) for x in sp):
                cells = " | ".join(fmt(x) for x in sp) + f" | {fmt(gm(sp))} | {fmt(min(sp))}"
            else:
                cells = " | ".join("–" for _ in range(nreg)) + (" | 1.00 | –" if r.get("status") == "failed" else " | – | –")
            w(head + cells + f" | {fmt(gm(ins)) if ins else '–'} |")
        w("")
        parts = []
        for m in MODELS:
            v = [s["retimed"] for s in tr if s["model"] == m and s["retimed"].get("status") in ("ok", "failed")]
            if v:
                vals = [gm(r["regime_speedups"]) if r.get("status") == "ok" and r.get("regime_speedups") else 1.0 for r in v]
                parts.append(f"{MNAME[m].split()[0]} {statistics.median(vals):.2f} (n={len(vals)})")
        left = sum(s["retimed"].get("status") not in ("ok", "failed") for s in tr)
        w("*Re-timed median regime score:* " + ("; ".join(parts) or "none") + (f"; {left} session(s) without a valid time." if left else "."))
        w("")

FAST_P = [1, 1.5, 2, 3]
BLOCKS = []  # (screen key, task, {model: [harness scores]}) for the model-contrast test


def new_screen_tables(sc, rows):
    """Time and SOL fraction, cost, and fast_p tables of one screen (decisions of 5 Dec)."""
    k = sc["key"]
    tasks = sorted({r["task"] for r in rows})
    by = defaultdict(list)
    for r in rows:
        by[(r["task"], r["model"])].append(r)
    for task in tasks:
        BLOCKS.append((k, task, {m: [harness_score(r) for r in by[(task, m)]] for m in MODELS if by[(task, m)]}))

    # (a) time and SOL fraction, next to the regime score
    if any(best_regimes(r) for r in rows):
        w(f"**Table {k}.S. Speed, time and speed-of-light fraction per model and task (median, 95% bootstrap interval, n sessions).** "
          "Regime score: as in Table " + k + ".1 (geometric mean of the regime speedups over the starter; a session without a correct submission counts as 1.00). "
          "Time: geometric mean over the regimes of the best correct submission's median time, in milliseconds (lower is better). "
          "SOL fraction: speed-of-light time divided by that time, geometric mean over the regimes (1.0 would mean the kernel runs at the machine's measured peak flop rate or memory bandwidth, whichever limits the task; higher is better). "
          "The speed-of-light time is recomputed with the corrected formulas of 5 Dec (every input read once and every output written once per timed call; a division counts as 4 flops) and " + PEAKS_TEXT + ". "
          "Time and SOL fraction are over the sessions that ended with a correct submission only, so they describe successful sessions. "
          "Starter SOL fraction: the same for the starter kernel, timed in the same evaluations. "
          "Intervals: 10,000 bootstrap resamples of the sessions, seed 0. With 2-4 sessions per cell an interval is little more than the range of the sessions; read them as a rough spread, not as firm bounds.")
        w("")
        w("| Task | Model | Correct / sessions | Regime score | Time (ms) | SOL fraction | Starter SOL fraction |")
        w("|---|---|---|---|---|---|---|")
        for task in tasks:
            for m in MODELS:
                v = by[(task, m)]
                if not v:
                    continue
                score = [r["gm"] or 1.0 for r in v]
                ok = [best_regimes(r) for r in v if best_regimes(r)]
                t_ms = [gm([x["candidate_median_s"] * 1e3 for x in rs]) for rs in ok]
                sol = [gm([x["sol_fraction"] for x in rs]) for rs in ok if all(x.get("sol_fraction") for x in rs)]
                base = [gm([x["sol_s"] / x["baseline_median_s"] for x in rs]) for rs in ok
                        if all(x.get("sol_s") and x.get("baseline_median_s") for x in rs)]
                w(f"| {TASKNAME[task]} | {MNAME[m]} | {sum(1 for r in v if r['gm'])} / {len(v)} | {med_ci(score)} | "
                  f"{med_ci(t_ms, '{:.1f}')} | {med_ci(sol, '{:.3f}')} | {med_ci(base, '{:.3f}')} |")
        w("")
        for task in tasks:
            names = []
            for r in rows:
                if r["task"] == task:
                    for x in best_regimes(r):
                        if x["name"] not in names:
                            names.append(x["name"])
            if not names:
                continue
            label = {"timed": sc["regimes"][task][0]}
            w(f"**Table {k}.S.{task[:2].upper()}. {TASKNAME[task]}: median time in milliseconds per regime, with the median SOL fraction in brackets.** "
              "Per model, the median over sessions with a correct submission (n in the last column) of the best correct submission's median time in each regime. "
              "Starter: the median over the same evaluations of the starter's time; the starter is the same code in every row, so differences in its row come from the inputs drawn and from machine load.")
            w("")
            w("| Model | " + " | ".join(label.get(n, n) for n in names) + " | n |")
            w("|---|" + "---|" * len(names) + "---|")
            starter = defaultdict(list)
            for m in MODELS:
                regs = [best_regimes(r) for r in by[(task, m)] if best_regimes(r)]
                if not regs:
                    continue
                cells = []
                for n in names:
                    xs = [x for rs in regs for x in rs if x["name"] == n]
                    starter[n] += [x["baseline_median_s"] for x in xs if x.get("baseline_median_s")]
                    t = [x["candidate_median_s"] * 1e3 for x in xs]
                    f = [x["sol_fraction"] for x in xs if x.get("sol_fraction")]
                    cells.append(f"{statistics.median(t):.1f} ({statistics.median(f):.3f})" if t and f else (f"{statistics.median(t):.1f}" if t else "–"))
                w(f"| {MNAME[m]} | " + " | ".join(cells) + f" | {len(regs)} |")
            w("| Starter | " + " | ".join(f"{statistics.median(starter[n]) * 1e3:.1f}" if starter[n] else "–" for n in names) + " | |")
            w("")

    # (b) cost
    if any(r["session"].get("tokens") for r in rows):
        w(f"**Table {k}.C. Cost per model and task.** Dollars are list price times the tokens counted in the session (the price table in `harness/akolbench/models.yaml`; its cache-read and cache-write prices are assumed at 0.1x and 1.25x the input price), not an invoice. "
          "Tokens: median per session, in thousands; input = uncached input tokens; reasoning tokens are part of the output count (the dollar figures match without adding them). "
          "$ per correct session = all dollars spent on the cell divided by the number of sessions that ended with a correct submission (failed sessions are paid for too). "
          "First correct = the first `run` or `submit` that passed the hidden correctness check: median agent step, median minutes of wall time since the session started (three sessions shared the machine, and wall time includes waiting for the judge), and median dollars spent until then; over the sessions that had one (n).")
        w("")
        w("| Task | Model | Sessions | Total $ | Median $ per session | $ per correct session | Input (k) | Cache read (k) | Cache write (k) | Output (k) | Reasoning (k) | First correct: step | minutes | $ | n |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for task in tasks:
            for m in MODELS:
                v = by[(task, m)]
                if not v:
                    continue
                cost = [r["cost"] for r in v]
                nok = sum(1 for r in v if r["gm"])
                tok = lambda key: f"{statistics.median([(r['session'].get('tokens') or {}).get(key) or 0 for r in v]) / 1e3:{'.1f' if key == 'input' else '.0f'}}"
                fc = [r["session"]["first_correct"] for r in v if r["session"].get("first_correct")]
                step = f"{statistics.median([f['agent_step'] for f in fc]):.0f}" if fc else "–"
                mins = f"{statistics.median([f['elapsed_s'] / 60 for f in fc]):.1f}" if fc else "–"
                usd = [f["cost_usd"] for f in fc if f.get("cost_usd") is not None]
                w(f"| {TASKNAME[task]} | {MNAME[m]} | {len(v)} | {sum(cost):.2f} | {statistics.median(cost):.2f} | "
                  + (f"{sum(cost) / nok:.2f}" if nok else "no correct session") + " | "
                  + " | ".join(tok(key) for key in ("input", "cache_read", "cache_write", "output", "reasoning"))
                  + f" | {step} | {mins} | " + (f"{statistics.median(usd):.2f}" if usd else "–") + f" | {len(fc)} |")
        w("")

    # (c) fast_p
    w(f"**Table {k}.F. fast_p: share of sessions that ended with a correct submission faster than p times the starter.** "
      "Faster = regime score (geometric mean of the regime speedups of the best correct submission) above p; every session counts in the denominator, a failed one as not faster. "
      "p = 1 is the share that beat the starter at all. Same measure as KernelBench's fast_p, on the regime score. Shares out of 2-4 sessions move in steps of 25-50%.")
    w("")
    w("| Task | Model | " + " | ".join(f"p = {p:g}" for p in FAST_P) + " |")
    w("|---|---|" + "---|" * len(FAST_P))
    for task in tasks:
        for m in MODELS:
            v = by[(task, m)]
            if v:
                w(f"| {TASKNAME[task]} | {MNAME[m]} | " + " | ".join(
                    f"{sum(1 for r in v if r['gm'] and r['gm'] > p)}/{len(v)}" for p in FAST_P) + " |")
    w("")


def contrast_tables():
    """The design's pre-specified model test: within-block permutation, tasks as blocks, Holm over model pairs."""
    if not BLOCKS:
        return
    w("## Model contrasts: the pre-specified test")
    w("")
    w("EXPERIMENT_DESIGN.md section 10 fixes the test of model differences before the data: a permutation test with tasks as blocks and a Holm correction. "
      "Here each block is one task in one screen. Its value for a model is the mean log harness score of that model's sessions on that task (harness score = max(1, regime score), a failed session counts as 1, as the design specifies). "
      "For two models, d = the difference of these means in each block; the test statistic is the sum of d over the blocks. "
      "Under no model difference the two labels are exchangeable within a block, so each block's d may flip sign: the p-value is the share of all 2^blocks sign patterns whose |sum| is at least the observed one (exact, two-sided). "
      "Holm-adjusted p-values correct for the three model pairs within each set of blocks (each screen, and the pooled set). "
      "How firm: the smallest possible p is 2 / 2^blocks (0.5 with 2 blocks, 0.25 with 3), so a single screen can never reach 0.05. "
      "The pooled table uses every task of every screen as a block; its blocks are not independent tasks (P5 and P7 recur across screens, with changes between them, on the same machine), so its p-values are optimistic. "
      "Ratio = exp(mean d), the typical factor by which the first model's score exceeds the second's.")
    w("")
    families = [(f"Screen {key}", [b for b in BLOCKS if b[0] == key]) for key in dict.fromkeys(b[0] for b in BLOCKS)]
    families.append(("All screens pooled", BLOCKS))
    w("| Blocks | Pair | Number of blocks | Ratio | p | Holm p | Smallest possible p |")
    w("|---|---|---|---|---|---|---|")
    for title, blocks in families:
        res = []
        for i, m1 in enumerate(MODELS):
            for m2 in MODELS[i + 1:]:
                d = [statistics.fmean(map(math.log, b[2][m1])) - statistics.fmean(map(math.log, b[2][m2]))
                     for b in blocks if m1 in b[2] and m2 in b[2]]
                if d:
                    res.append((f"{MNAME[m1].split()[0]} vs {MNAME[m2].split()[0]}", d, sign_flip_p(d)))
        for (name, d, p), h in zip(res, holm([r[2] for r in res])):
            w(f"| {title} | {name} | {len(d)} | {math.exp(statistics.fmean(d)):.2f} | {p:.3f} | {h:.3f} | {2 / 2 ** len(d):.3f} |")
    w("")


w("# AKOL screening results: all tables")
w("")
RETIMED = [s for s in SESSIONS if s.get("retimed") and s["retimed"].get("status") in ("ok", "failed")]
# Sessions whose final.json did not match the study's final_batch.json (export_sessions.py): a batch ran, but its values are not shown.
WITHHELD = [s for s in SESSIONS if s.get("retimed_provenance_mismatch")]
withheld = (f" Re-timed results of {len(WITHHELD)} session(s) ({', '.join(sorted({s['study'] for s in WITHHELD}))}) are withheld: their final.json does not match the study's final_batch.json." if WITHHELD else "")
if RETIMED:
    w("**Where the timings come from.** Unless a table says otherwise, every screen number is the in-session timing of a `submit` (5 interleaved repetitions of starter and candidate), taken while three sessions ran at once. Tables marked **re-timed** instead give the times of one `akol final-batch` run over the study (for each session the submission selected by the batch, all jobs in one random order); in-session values of the same submission are shown next to them. Studies re-timed: " + ", ".join(sorted({s["study"] for s in RETIMED})) + "." + withheld)
elif any(s.get("retimed") for s in SESSIONS):
    w("**Where the timings come from.** Every screen number is the in-session timing of a `submit` (5 interleaved repetitions of starter and candidate), taken while three sessions ran at once. An `akol final-batch` run exists for " + ", ".join(sorted({s["study"] for s in SESSIONS if s.get("retimed")})) + ", but it produced no valid re-timed measurement (every job ended as `not_timed` or `infrastructure_error`)." + withheld)
elif WITHHELD:
    w("**Where the timings come from.** Every screen number is the in-session timing of a `submit` (5 interleaved repetitions of starter and candidate), taken while three sessions ran at once. No verified re-timed measurements are available." + withheld)
else:
    w("**Where the timings come from.** Every screen number is the in-session timing of a `submit` (5 interleaved repetitions of starter and candidate), taken while three sessions ran at once. None has been re-timed with `akol final-batch`.")
w("")
w("Generated by `results/make_tables.py` from `results/sessions.jsonl` and `results/recall/`; rerun it to refresh. This file holds data and computed summaries only; what the results mean is in `../RESULTS.md`, and why the design changed is in `../CHANGES.md`.")
w("")
w("## How to read these tables")
w("")
w("| Term | Meaning |")
w("|---|---|")
w("| Session | One agent run: a model (mini-SWE-agent) gets the task, a slow correct starter kernel and a shell, for a fixed number of steps (40 or 60). Machine: Apple M5 laptop, C++, CPU only. Three sessions ran at the same time, so timings are noisy. |")
w("| Speedup | Time of the starter kernel divided by time of the agent's kernel, measured in interleaved repetitions in the same evaluation. 2.0 = twice as fast as the starter; below 1.0 = slower than the starter. |")
w("| Regime | A hidden input family the kernel is timed on (defined per task below). Each task has 4-5 regimes; the textbook optimization wins in some and loses in others. |")
w("| Regime score | Geometric mean of the regime speedups of the submission shown in the row. In-session tables show the session's best correct submission (best = highest regime score); re-timed tables show the submission selected by the batch. Not floored: a regime below 1 pulls it down. Used in all screen tables. |")
w("| Harness score | What the harness itself reports: max(1, speedup) for a task without regimes, or max(1, regime score) for a task with regimes. A wrong or missing answer counts as 1.00 (the starter). Used in the signal-test and recall tables. |")
w("| Min | The slowest regime of that submission (the regime the agent handled worst). |")
w("| fail | The session ended with no correct submission. Counted as 1.00 (the starter) in medians, and ranked lowest in the rank tests. |")
w("| Submissions (correct) | Scored submissions the agent made (cap 5), and how many passed the hidden correctness check. |")
w("| Time | Median wall time of one timed call of a kernel (5 interleaved repetitions in one evaluation), from the judge process. |")
w("| SOL fraction | Speed-of-light time divided by the kernel's time. Speed-of-light time = max(flops / peak flop rate, compulsory bytes / memory bandwidth) for the whole timed call: every input read once, every output written once, a division counted as 4 flops; " + GLOSSARY_PEAKS + ". 1.0 = at the measured peak; it is a reference, not a hard bound. Recomputed on 5 Dec for P5 and P7, whose formulas until then counted the matrix once per product or solve (see `../CHANGES.md`). |")
w("| fast_p | Share of sessions that ended with a correct submission whose regime score is above p (faster than p times the starter). |")
w("| First correct | The first `run` or `submit` of a session that passed the hidden correctness check. |")
w("| Expert | Our own reference solution, timed on the same laptop while the task was built, with other work running, not under screening conditions. |")
w("")
w("### Regimes")
w("")
w("**P5, mixed-precision sparse matrix-vector product.** Each 8x8 block may be stored in a lower precision (or dropped) if a per-row error bound still holds; R = number of chained products per call.")
w("")
w("| Regime | Input | Right choice |")
w("|---|---|---|")
w("| decay (R = 32) | block magnitudes fall by a factor of 10^14 away from the diagonal | mix of formats per block: drop, int8, int16, float32, float64 |")
w("| uniform (R = 32) | all blocks the same small size | int8 everywhere |")
w("| loud (R = 32) | 2% of blocks large, the rest small | per-block choice; one format for all must be float64 |")
w("| tight (R = 32) | all blocks large | float64 only (compression cannot help) |")
w("| decay_r1 (R = 1) | decay's matrix, one product | do not compress: preparing costs more than it saves |")
w("")
w("**P6, charge deposition.** Particles add charge to the 8 surrounding cells of a 3D periodic grid.")
w("")
w("| Regime | Input | What it tests |")
w("|---|---|---|")
w("| clouds | 512 small clouds hold 90% of the particles | moderate clustering |")
w("| uniform | particles spread evenly, random order | random scattered writes |")
w("| dense | 60% of particles in 3-5 tight clouds | contention on hot cells, load balance |")
w("| sorted | uniform, already sorted by cell | sorting is wasted work |")
w("| sparse | about 32k particles on a grid of about 160^3 (size drawn per call since 4 Dec; screens 1-2 used exactly 32,768 on 160^3) | clearing the grid dominates |")
w("")
w("**P7, sparse lower-triangular solve**, R chained solves with the same matrix per call (from screen 2 on). Depth = number of dependency levels.")
w("")
w("| Regime | Matrix structure | Depth | R | Textbook level scheduling |")
w("|---|---|---|---|---|")
w("| wide | few wide levels | 6-14 | 32 | wins |")
w("| hubs | single-row 'hub' levels between wide segments | 161-281 | 32 | wins |")
w("| mesh | 27-point 3D stencil, natural order | 300-1000 | 32 | loses |")
w("| chain | long chain of narrow levels | ~n/8 | 8 | loses badly |")
w("| wide_r1 | as wide | 6-14 | 1 | loses (analysis cannot pay for one solve) |")
w("")
w("In screen 1, P7 (sparse triangular solve) had one solve per call and regimes mesh, chain, wide, hubs; P5 (mixed-precision matrix-vector product) had regimes decay, uniform, loud, tight, timed at R = 32 products per call.")
w("")

# Signal test: the abandoned twin design, kept because it is why the design changed.
sig = [s for s in SESSIONS if s["study"] == "signal"]
if sig:
    w("## Signal test (3 Dec): textbook kernels against twins")
    w("")
    w("*The first design.* Each of four well-known kernels (2D Gray-Scott, Lorenz ensemble, pair fields, sparse matrix-vector product) was paired with a 'twin': the same kernel with one stated change that makes the memorized optimization wrong. If agents copy recipes from memory, twins should show more wrong versions and lower scores than their textbook partners. 40 steps per session, 3 sessions per model and task. **First tested version wrong** = the agent's first `run` or `submit` failed the hidden correctness check. **Harness score** = the session's speedup over the starter, floored at 1 (see the glossary).")
    w("")
    w("**Table S.1. Signal test per model and task role.** textbook = famous kernel; twin = its changed version.")
    w("")
    w("| Model | Role | Sessions | Ended with a correct submission | First tested version wrong | Median harness score | Cost ($) |")
    w("|---|---|---|---|---|---|---|")
    for m in ["haiku-5-5", "sonnet-5-5", "opus-5-5", "fable-5-2"]:
        for role in ("textbook", "novel"):
            g = [s for s in sig if s["model"] == m and s["role"] == role]
            if not g:
                continue
            ok = sum(any(j["correct"] for j in s["judged"] if j["kind"] == "submit") for s in g)
            fw = sum(bool(s["judged"]) and not s["judged"][0]["correct"] for s in g)
            med = statistics.median(s["in_session_score"] or 1.0 for s in g)
            w(f"| {MNAME.get(m, 'Fable 5.2')} | {'twin' if role == 'novel' else role} | {len(g)} | {ok} ({ok/len(g):.0%}) | {fw} ({fw/len(g):.0%}) | {med:.1f} | {sum(s['cost_usd'] for s in g):.2f} |")
    w("")
    w("What this table shows, and why the twin design was dropped: `../CHANGES.md` section 3.")
    w("")

summary4 = None
for sc in SCREENS:
    rows = load(sc["study"])
    if not rows:
        continue
    k = sc["key"]
    cost = sum(r["cost"] for r in rows)
    w(f"## {sc['title']}")
    w("")
    w(f"*{sc['when']}; {len(rows)} sessions finished; {sc['steps']} steps per session; API cost ${cost:.2f}.* {sc['note']}")
    w("")
    w(f"**Table {k}.1. Regime score per session (geometric mean of the regime speedups over the starter); median in brackets.**")
    w("")
    w("| Task | " + " | ".join(MNAME[m] for m in MODELS) + " |")
    w("|---|" + "---|" * len(MODELS))
    by = defaultdict(list)
    for r in rows:
        by[(r["task"], r["model"])].append(r)
    meds = {}
    for task in sorted({r["task"] for r in rows}):
        cells = []
        for m in MODELS:
            v = sorted(by[(task, m)], key=lambda r: r["rep"])
            if not v:
                cells.append("–")
                continue
            vals = [fmt(r["gm"]) if r["gm"] else "fail" for r in v]
            med = statistics.median([r["gm"] or 1.0 for r in v])
            # Medians count a fail as 1.0 (the starter); the rank tests below rank a fail lowest.
            meds[(task, m)] = (med, [r["gm"] or 1.0 for r in v], [r["gm"] or 0.0 for r in v])
            cells.append(", ".join(vals) + f" (median {med:.2f})")
        w(f"| {TASKNAME[task]} | " + " | ".join(cells) + " |")
    w("")
    j = 2
    for task in sorted({r["task"] for r in rows}):
        tr = [r for r in rows if r["task"] == task]
        nreg = max((len(r["regimes"]) for r in tr if r["regimes"]), default=0)
        names = sc["regimes"][task][:nreg]
        w(f"**Table {k}.{j}. {TASKNAME[task]}: speedup over the starter in each regime, per session.** The first regime column is regime 1, which the harness reports as the session's `speedup`; the regime score uses all regimes.")
        w("")
        w("| Model | Session | Steps used | Cost ($) | Submissions (correct) | " + " | ".join(names) + " | Regime score | Min |")
        w("|---|---|---|---|---|" + "---|" * nreg + "---|---|")
        for r in sorted(tr, key=lambda r: (MODELS.index(r["model"]), r["rep"])):
            head = f"| {MNAME[r['model']]} | {r['rep']} | {r['steps']} | {r['cost']:.2f} | {r['nsub']} ({r['nok']}) | "
            if r["regimes"]:
                w(head + " | ".join(fmt(x) for x in r["regimes"]) + f" | {fmt(r['gm'])} | {fmt(min(r['regimes']))} |")
            else:
                w(head + " | ".join("–" for _ in range(nreg)) + " | fail | – |")
        w("")
        j += 1
    w(f"**Summary, screen {k} (computed; secondary and descriptive).** Median and range of the session scores; p = exact two-sided Mann-Whitney test between two models on the regime scores within one task, with a fail ranked lowest; in brackets the Holm-adjusted p over the model pairs of that task. These per-task tests are descriptive only: the pre-specified test of model differences is the within-task permutation test in the section *Model contrasts* below. The smallest possible p is 0.333 with 2 sessions per model, 0.100 with 3 and 0.029 with 4. What these numbers mean is discussed in `../RESULTS.md`.")
    w("")
    for task in sorted({r["task"] for r in rows}):
        parts = []
        for m in MODELS:
            if (task, m) in meds:
                med, vals, _ = meds[(task, m)]
                parts.append(f"{MNAME[m].split()[0]} {med:.2f} ({min(vals):.2f}-{max(vals):.2f}, n={len(vals)})")
        pairs = []
        for i, m1 in enumerate(MODELS):
            for m2 in MODELS[i + 1:]:
                if (task, m1) in meds and (task, m2) in meds:
                    a, b = meds[(task, m1)][2], meds[(task, m2)][2]
                    sep = " (no overlap)" if min(a) > max(b) or min(b) > max(a) else ""
                    pairs.append((f"{MNAME[m1].split()[0]} vs {MNAME[m2].split()[0]}", mann_whitney_p(a, b), sep))
        adj = holm([p for _, p, _ in pairs])
        tests = [f"{name} p = {p:.3f} (Holm {h:.3f}){sep}" for (name, p, sep), h in zip(pairs, adj)]
        w(f"- {TASKNAME[task]}: " + "; ".join(parts) + ". " + "; ".join(tests) + ".")
    w("")
    # Where the Opus-Haiku gap comes from: per regime, the ratio of geometric means and its share of the total log gap.
    for task in sorted({r["task"] for r in rows}):
        hi = [r["regimes"] for r in rows if r["task"] == task and r["model"] == "opus-5-5" and r["regimes"]]
        lo = [r["regimes"] for r in rows if r["task"] == task and r["model"] == "haiku-5-5" and r["regimes"]]
        if not hi or not lo or len({len(x) for x in hi + lo}) != 1:
            continue
        names = sc["regimes"][task][:len(hi[0])]
        gaps = [sum(math.log(x[i]) for x in hi) / len(hi) - sum(math.log(x[i]) for x in lo) / len(lo) for i in range(len(names))]
        total = sum(gaps)
        if total <= 0:
            continue
        w(f"*{TASKNAME[task]}, where the Opus-Haiku gap comes from:* per regime, Opus's geometric-mean speedup divided by Haiku's, and that regime's share of the total gap on a log scale (shares add to 100%; a negative share means Haiku was faster there).")
        w("")
        w("| " + " | ".join(names) + " |")
        w("|" + "---|" * len(names))
        w("| " + " | ".join(f"{math.exp(g):.2f}x ({100 * g / total:.0f}%)" for g in gaps) + " |")
        w("")

    new_screen_tables(sc, rows)
    retimed_tables(sc)

contrast_tables()

# recall
w("## One-shot recall: one model call, no tools, no testing")
w("")
w("Measures how much of the result a model gets from memory in a single reply. The score here is the harness score (floored at 1, so a wrong or missing answer shows 1.00). **cut off** = the reply hit its output limit before any code was written (Opus spends the whole budget thinking; limit 16,000 tokens before 14:00, 32,000 after).")
w("")
w("**Table R.1. Recall results, in time order.** Task versions: 02:xx = screen 1 versions; 06:xx = screen 2 versions; 08:xx = P7 (sparse triangular solve) with the pipelining hole closed; 14:xx = screen 4 versions.")
w("")
w("| Time (4 Dec) | Task | Model | Result | Harness score | Cost ($) |")
w("|---|---|---|---|---|---|")
recs = sorted(glob.glob(str(HERE / "recall/p[567]-*/recall.json")), key=lambda f: (Path(f).parent.name.rsplit("-", 2)[-2:], f))
for f in recs:
    t = json.load(open(f))
    when = Path(f).parent.name.rsplit("-", 2)[-2:]
    out_tok = (t.get("usage") or {}).get("output")
    res = "correct" if t["correct"] else ("cut off" if t.get("truncated") or out_tok in (16000, 32000) else ("no code found" if not t["parsed"] else "wrong"))
    w(f"| {when[1][:2]}:{when[1][2:4]} | {TASKNAME.get(t['task'], t['task'])} | {MNAME.get(t['model_requested'].split('claude-')[-1], t['model_requested'])} | {res} | {t.get('score') or 1:.2f} | {t.get('cost_usd') or 0:.2f} |")
w("")
from collections import Counter
rc = Counter()
for f in recs:
    t = json.load(open(f))
    out_tok = (t.get("usage") or {}).get("output")
    res = "correct" if t["correct"] else ("cut off" if t.get("truncated") or out_tok in (16000, 32000) else ("no code found" if not t["parsed"] else "wrong"))
    rc[(MNAME.get(t["model_requested"].split("claude-")[-1], t["model_requested"]), res)] += 1
w("**Summary, recall (computed).** " + "; ".join(
    f"{m}: " + ", ".join(f"{rc[(m, r)]} {r}" for r in ("correct", "wrong", "cut off", "no code found") if rc[(m, r)])
    for m in [MNAME[x] for x in MODELS]) + ". Discussed in `../RESULTS.md` section 2.6.")
w("")
tw = sorted(f for f in glob.glob(str(HERE / "recall/*/recall.json")) if not Path(f).parent.name.startswith(("p5-", "p6-", "p7-")))
if tw:
    w("**Table R.2. Recall on the twin-design tasks (3 Dec), against full sessions.** Session median = median harness score of the same model on the same task in the signal test (none for `gs3d`, which was not in it).")
    w("")
    w("| Task | Model | Recall result | Recall harness score | Session median harness score |")
    w("|---|---|---|---|---|")
    for f in tw:
        t = json.load(open(f))
        m = t["model_requested"].split("claude-")[-1]
        g = [s["in_session_score"] or 1.0 for s in SESSIONS if s["study"] == "signal" and s["task"] == t["task"] and s["model"] == m]
        out_tok = (t.get("usage") or {}).get("output")
        res = "correct" if t["correct"] else ("cut off" if t.get("truncated") or out_tok in (8192, 16000, 32000) else ("no code found" if not t["parsed"] else "wrong"))
        w(f"| {t['task']} | {MNAME.get(m, 'Fable 5.2')} | {res} | {t.get('score') or 1:.2f} | {statistics.median(g):.2f} |" if g else f"| {t['task']} | {MNAME.get(m, 'Fable 5.2')} | {res} | {t.get('score') or 1:.2f} | – |")
    w("")

w("## Expert and recipe gap tables")
w("")
w("Measured while building the tasks (same harness, machine loaded): `../harness/tasks/p5-mpspmv/authoring/gaps.md`, `../harness/tasks/p6-deposit/authoring/gaps.md`, `../harness/tasks/p7-sptrsv/authoring/gaps.md`.")
w("")

(HERE / "TABLES.md").write_text("\n".join(out))
print("written", len(out), "lines")
