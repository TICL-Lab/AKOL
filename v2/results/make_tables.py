"""Write every result table to TABLES.md, from sessions.jsonl and recall/ in this folder.

Usage: python3 make_tables.py
sessions.jsonl is produced from the raw trial records by export_sessions.py.
"""
import glob, json, math, statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SESSIONS = [json.loads(l) for l in open(HERE / "sessions.jsonl")]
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
                         nsub=len(subs), nok=len(ok), regimes=r, gm=gm(r) if r else None))
    return rows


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
    w(f"**Summary, screen {k} (computed).** Median and range of the session scores; p = exact two-sided Mann-Whitney test between two models on the regime scores, with a fail ranked lowest (not corrected for multiple comparisons; the smallest possible p is 0.333 with 2 sessions per model, 0.100 with 3 and 0.029 with 4). What these numbers mean is discussed in `../RESULTS.md`.")
    w("")
    for task in sorted({r["task"] for r in rows}):
        parts = []
        for m in MODELS:
            if (task, m) in meds:
                med, vals, _ = meds[(task, m)]
                parts.append(f"{MNAME[m].split()[0]} {med:.2f} ({min(vals):.2f}-{max(vals):.2f}, n={len(vals)})")
        tests = []
        for i, m1 in enumerate(MODELS):
            for m2 in MODELS[i + 1:]:
                if (task, m1) in meds and (task, m2) in meds:
                    a, b = meds[(task, m1)][2], meds[(task, m2)][2]
                    sep = " (no overlap)" if min(a) > max(b) or min(b) > max(a) else ""
                    tests.append(f"{MNAME[m1].split()[0]} vs {MNAME[m2].split()[0]} p = {mann_whitney_p(a, b):.3f}{sep}")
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

    retimed_tables(sc)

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
