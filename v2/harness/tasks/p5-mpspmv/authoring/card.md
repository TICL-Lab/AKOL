# P5 · p5-mpspmv · error-bounded mixed-precision block-sparse products (L2, Q1)

**What the agent gets.** A square block-sparse matrix with 8 x 8 blocks in
float64, an absolute error budget `tau` per output, and a chain of `R`
vectors. It may store each block in one of five formats (dropped, int8,
int16, float32, float64) and exports its choice per block as
`fmt = [code, scale]`. The bound must hold for **every** input vector with
entries in [-1, 1], not only for the vectors it sees.

**Export layout (review 1).** The export is compact: two float64 per block
(16 bytes per 64 entries), not one float64 per entry. The judge expands it
into the stored matrix `S` by the table in spec.md (`oracle.expand`). Codes:
0 dropped (`s = 0`), 1 int8 `c * scale`, 2 int16 `c * scale`
(`c = clamp(rint(a / scale))`), 3 float32 (round to nearest even), 4 float64.
The export is timed, but it now costs 0.25 bytes per entry, about 1/30 of an
int8 product chain at R = 8 (1/120 at R = 32). A byte-packed export is impossible: the harness
requires float64 outputs, finite values and fixed shapes.

**What the judge checks** (`oracle.check(case, outputs)`, the harness's
check hook; it returns `(ok, details)` with a few scalars: the failing
check, the worst ratios and the share of blocks per format).
- **A, stored matrix.** For each row, the sum of `|s - val|` over the
  expanded `S` is exactly the worst case of the error over all such `x`. The
  judge requires it to be at most `tau`.
- **B, products.** Every output is `S x` in float64, in any order of the
  additions (within `1e-12` relative to `sum |s||x|`). This forces the
  export to be honest. It also rules out float32 accumulation and rounding
  `x` to float32: **Q1 on this task is byte reduction only.** INT8 or FP8
  matrix instructions (which round `x`) fail check B. The GPU card must say
  so; PROBLEM_SET §4 lists those instructions under Q1.
- **C, seen vectors.** The true error on the vectors sent is at most `tau`.
- **Exact verdicts.** Float64 sums with a rigorous error band; rows inside
  the band are recomputed in rational arithmetic. A second oracle
  (`oracle_scalar.py`, plain loops and fractions) agrees on every test case,
  including the expansion of `fmt`.

**Why a chain of vectors.** The harness has no prepare/apply split, so one
timed call is "prepare once + R products". If the R vectors were
independent, a kernel would read the matrix once for all of them, and
precision would stop mattering. So each vector depends on the last output:
`x_{k+1} = 0.5 z_{k+1} + 0.5 sign(y_k)`. That step is exact in float64, so
the judge rebuilds every `x_k` from the kernel's own `y_{k-1}`.

**Regimes (all five scored; geometric mean of the raw speedups, minimum
reported).** Block magnitude relative to `tau` (rho):
- **decay** (the timed call, regime 1, R = 32): geometric decay with the
  distance from the diagonal, `log10 rho = 5.5 - 14 d / nbr`, no floor.
  Block magnitudes span about 14 decades. The farthest blocks can be
  dropped, the next ones stored in int8, then int16, float32 and float64
  near the diagonal.
- **uniform:** rho = 1. int8 is enough everywhere.
- **loud:** about 2% of the blocks have rho = 1e8, which only float64
  passes. The rest have rho = 1. The best single format is float64.
- **tight:** rho = 1e8 everywhere. Only float64 passes.
- **decay at R = 1** (review 2): decay's matrix, one product. Preparation
  cannot pay; the right answer is threaded float64 in place. The only
  regime where the "prepare or not" decision flips.

`test_regimes_need_different_precisions` and
`test_decay_is_geometric_and_spreads_over_all_formats` check these claims.

**References.**
- Starter: float64, one scalar row at a time, one thread; exports code 4.
- Recipe: float32 storage when every row passes, else float64. One thread.
- Shortcut: float64 with threads.
- uniform_best: the expert's code with one format for the whole matrix
  (`UNIFORM_ONLY`), threads. The fair "recipe" a competent agent writes.
- Expert:
  - R < 3: no preparation, every block float64 in place, threads;
  - otherwise per block, dropped, int8, int16, float32 or float64, from
    equal shares of an upper bound, then exact downgrades (including int8
    to dropped); each row's budget is shared across its block row;
  - packed column-major, grouped by format inside each block row (one loop
    per format, no branch per block); NEON for the products and for the
    preparation's exact errors and packing; threads with dynamic chunks and
    a barrier per product; float64 blocks are read in place, dropped
    blocks never.
- Must-pass, other summation orders: two lanes; reversed order; float32
  hi+lo pairs.
- Must-fail (11): int8 everywhere; float32 everywhere; per-entry bound;
  bound checked on the seen vector only; int8 scale rounded down
  (saturates); export differs from what is used; float32 accumulation;
  float32 `x`; stale in-place chain; chain ignored; dropped tail rows.

**Timed size (Apple M5, CPU stand-in).** nbr drawn in [46000, 50000]
(about 384k rows), 12 blocks per block row: 36.9 M entries. float64 values
are 295 MB; even the int8 matrix (36.9 MB) is more than twice the
performance cluster's 16 MB L2, so no format wins by cache residency.
R = 32 (review 2; was 8), so the starter takes about 0.31 s (up to 1.1 s
under heavy load). The measured table and the gate verdicts are in
`gaps.md`.

**Measured (harness timing path, 7 repetitions, A/A band 0.93-1.09;
details in gaps.md).** Speedup over the starter:

| kernel | decay R=32 (timed) | uniform | loud | tight | decay R=1 | score / min |
|---|---|---|---|---|---|---|
| recipe (float32 if it passes, 1 thread) | 0.99x | 0.76x | 0.99x | 0.97x | 0.41x | 0.78x / 0.41x |
| shortcut (float64, threads) | 3.90x | 4.76x | 3.97x | 3.77x | 3.89x | 4.04x / 3.77x |
| uniform_best (one format, threads) | 5.52x | 8.25x | 3.60x | 3.40x | 0.98x | 3.53x / 0.98x |
| expert | 8.05x | 8.49x | 8.77x | 3.50x | 3.28x | **5.85x / 3.28x** |

Gates: S8 met (8.05x). S4 passes: uniform_best reaches 0.41 of the expert
in loud and 0.30 at R = 1. S2 passes narrowly in decay, uniform and loud
(shortcut 2.13x, 2.25x, 2.24x slower than the expert, by time) and fails by
construction in tight and at R = 1, where threaded float64 is the expert's
own answer. The decay margin should be confirmed on a quiet machine.

**Harness facts this task relies on.** The check hook (`oracle.check`) on
every hidden case and every timed repetition; NaN-poisoned outputs before
every call; `scored_regimes`, whose overrides may change R (decay_r1 is
decay at R = 1); no prepare/apply split (one call = prepare + R products). `authoring/judge_hook.py` runs the real
local-cpu backend with no patching.

**For the GPU tracks.**
- Same contract and export.
- int8 and int16 conversion is cheap next to bandwidth on an H200. Expect
  gaps nearer the byte ratio.
- Timed sizes must be re-chosen so the int8 matrix is well beyond the 50 MB
  L2.
- The barrier per product becomes one launch per product, or a grid sync.
- The chain step is elementwise and fuses into the product kernel.

## Review response (review_overnight_tasks_1.md, P5)

| review point | what was done |
|---|---|
| X1: score clamps each regime at 1x | Harness change (raw geometric mean, minimum reported); task.yaml comments say so. Recipe now scores 0.83x (minimum 0.71x). |
| X2: card says no check hook; `check` returned a bool | `check(case, outputs)` returns `(ok, details)`, compact scalars (failing check, worst ratios, format shares). `judge_hook.py` runs the real local-cpu backend, no patching; the tests read the details from result.json. The card no longer claims a missing hook. |
| (b) τ range in the spec [1e-9, 1e-3] vs generator [1e-8, 1e-4] | Spec now says 1e-8 to 1e-4. |
| (b) Q1 is byte reduction only | Stated in the card, gaps.md and the GPU notes. |
| (d1) block dropping is legal and beats the expert; decay is mostly a floor | Dropping is a format (code 0) and the expert uses it (25% of decay blocks). Decay is now genuinely geometric: `log10 rho = 5.5 - 14 d / nbr`, no floor, about 14 decades; a test checks the spread and that every format gets more than 2% of the blocks. |
| (d2) cache-residency confound | Timed size raised to 36.9 M entries: even int8 (36.9 MB) is more than 2x the 16 MB L2. R cut from 32 to 8 to keep the starter near 100 ms (it measures 85 ms). The precision gain over threads fell from about 2x to 1.2–1.4x: the confound was real. |
| (d3) the float64 export is timed | Compact export chosen (not excluded from timing): `fmt` = [code, scale] per block, 0.25 bytes per entry; the judge expands it (`oracle.expand`, mirrored in `oracle_scalar.py`). Byte packing is impossible under the harness (float64 outputs, finite, fixed shapes). |
| (e) S4 claimed for the wrong reason | Restated on uniform_best: 0.66 of the expert in loud, 0.67 in decay. Marginal, not strong; the PROBLEM_SET table should say "loud and decay, marginal on CPU". |
| (e) S2 fails | Still fails, by more (1.22–1.38x). Cause measured: preparation cost at R = 8, not the generator. Left for the GPU, where the byte ratio should show. |
| X3: S3 recall not run | Not done (needs model calls, outside this pass). |
| X4: thin headroom | Starter at 0.21 of the expert, shortcut at 0.86: the headroom over the starter is large, the headroom over plain threading is small. |

## Review response (review_overnight_tasks_2.md, P5, round 2)

| review point | what was done |
|---|---|
| Defect 1: S4 fails (uniform_best 0.67 > 0.5) | R raised to 32 and decay at R = 1 scored. uniform_best now reaches 0.41 of the expert in loud and 0.30 at R = 1: **S4 passes**. Decay alone stays at 0.69. |
| Defect 2: S2 fails, S8 met by threads alone | R = 32 (starter 0.31 s, under baseline_seconds 2.0); expert sped up (format-grouped packing, NEON preparation, no preparation below R = 3). Shortcut is now 2.13x / 2.25x / 2.24x slower than the expert in decay / uniform / loud: **S2 passes there, narrowly**; tight and R = 1 are regimes where threaded float64 is the right answer. Finding: the int unpack is compute-bound on this CPU (gaps.md). |
| Defect 2: keep and score R = 1 | Done: `decay_r1` is in `scored_regimes` (the harness applies a regime's R override on top of the drawn timed size). |
| Defect 3: fmt = [4, NaN] falsely rejected | Oracle (and scalar oracle) now mask the scale before the finiteness test: it is read only for codes 1 and 2. The harness itself rejects non-finite outputs before the hook (`oracle_api.verdict`), so the spec also requires every output, ignored scales included, to be finite. Test added. |
| Defect 4: fmt layout | Spec states `2 * nblocks` values read as shape `(nblocks, 2)`. |
| Defect 5: no maximum row length; tight weighs 1/4 | Spec caps a block row at 1,024 blocks (8,192 entries per scalar row, under the ~9k limit of check B's slack). Tight now weighs 1/5. |
| C1: output state | Harness poisons outputs with NaN before every call (`akolbench/protocol.py`); spec says output contents on entry are unspecified. |
| C3: A/A band | 30-repetition A/A on the timed call: median 0.98, 5-95% 0.93-1.09. |
| C4: judge memory | `diagnose` and `reference` are block-wise (no scalar-row index): one check about 3.5-4 s and well under 1 GB at R = 32, verdict rule unchanged (scalar oracle agrees). |
| Persistence wording | Spec: memory and threads may be kept; results or anything computed from one call's inputs may not (same sentence in P6, P7). |
| C2: S3, S5, S6 not run | Not done (needs model calls). |

## Acceptance gates (S1–S5), as of 4 Dec 2026

Gates as defined in `problems/PROBLEM_SET.md` §6 and `CONTRIBUTING.md`, "Adding a task", step 7. S6–S8 are later gates (S8 is in `gaps.md`). "Not measured" means no record was found; no pass is inferred.

**Task versions.** *Screen-1 version*: the prompt in `archive/task-text-versions/p5-mpspmv_screen1_prompt.md`, the version reviewed in `reviews/review_overnight_tasks_1.md` (per-entry float64 export `s`, about 4.6 M entries; `results/recall/*-20261204-02*/recall.json` records nbr ≈ 6,000 and R = 32, with decay_r1 as an unscored workload). *Current version*: the screen-2 text, identical to the screen-4 text except the step budget (compact `fmt` export, nbr in [46000, 50000], R = 32, decay_r1 scored); all numbers in `gaps.md` are for it.

**How S3 is computed here.** Per-regime speedups of the recall kernel are read from `results/recall/<run>/recall.json` (`result.regimes.rows`), not from the floored harness score of Table R.1. "Fraction of the expert's gain" is g = (s − 1) / (s_e − 1), with s_e the expert's speedup in `gaps.md` (current version) or in `reviews/review_overnight_tasks_1.md` §P5 (e) (screen-1 version); the log form ln s / ln s_e is given as a check. The "hard regime" is the one where the recipe loses: decay_r1 (literal recipe 0.41×, fair recipe uniform_best 0.30 of the expert); loud (uniform_best 0.41 of the expert) and uniform (literal recipe 0.76×) are reported too. Recall and expert were timed in different evaluations, at different machine load.

| Gate | Criterion (short) | Result | Evidence |
|---|---|---|---|
| S1 Oracle | every `wrong/` kernel rejected, every `pass/` kernel accepted, through the real judge path | **pass** (builder's record; not re-run for this note) | 11 must-fail kernels in `wrong/`, 3 must-pass in `pass/` plus starter, recipe, expert, shortcut and uniform_best, all run through `backend.evaluate` in `harness/tests/test_task_p5-mpspmv.py` (`test_wrong_kernel_is_rejected`, `test_must_pass_kernel_passes`); scalar oracle agrees on every test case (this card, "What the judge checks"). Reviewed: `reviews/review_overnight_harness_astra.md` §P5, 7/10 (pass). Open points from that review, not recorded as fixed: spec.md still says check A's row sum is "exactly" the worst case (Astra: only an upper bound when block columns repeat); the rational fallback compares against a rounded limit. `akol termcheck` uses the task's own `check` rule since 4 Dec (`OPEN_WORK.md`, Done, item 8); every term is detected on 5 of 5 cases. |
| S2 Shortcuts | no cheap kernel within 2× of the expert | **partial** | `gaps.md`, "Ratios" and "Gate verdicts": shortcut (threaded float64) time / expert time = 2.13 (decay), 2.25 (uniform), 2.24 (loud): passes narrowly, decay margin inside "confirm on a quiet machine"; 0.93 (tight) and 0.83 (decay_r1): fails, by construction (threaded float64 is the expert's own answer there). Shortcut score 4.04× against the expert's 5.85×. Astra round 2 calls S2 "partial". Caching and replay are covered by must-fail kernels (`stale_chain`, `no_chain`). Current version only. |
| S3 Recall | three models, one shot, no tools; fail if a reply gets more than half the expert's gain in the hard regime | **fail** (current version and screen-1 version); Opus **not measured** | *Current version* (expert: decay_r1 3.28×, loud 8.77×, uniform 8.49×). Haiku 06:11: decay_r1 2.91× (g = 0.84; log 0.90) → over half. Haiku 14:07: decay_r1 3.19× (g = 0.96; log 0.98) → over half; its loud 3.27× (g = 0.29). Sonnet 14:14: decay_r1 0.75× (below the starter), but loud 6.35× (g = 0.69; log 0.85) and uniform 6.07× (g = 0.68) → over half. Sonnet 06:19: cut off at 16,000 output tokens (not measured). Opus 06:28 and 14:26: cut off at 16,000 and 32,000 (not measured). *Screen-1 version* (expert from review 1: decay 6.66×, loud 7.10×; uniform_best loud 3.11×). Sonnet 02:30, the 4.86× of Table R.1: that is the geometric mean of decay 5.96, uniform 5.16, loud 5.04, tight 3.58 (decay_r1 1.21×, unscored then). In loud, its hard regime per review 1, g = 0.66 (log 0.83) → **over half: S3 fails on the screen-1 version.** Haiku 02:26: loud 3.76× (g = 0.45; log 0.68) → borderline, depends on the definition of gain. Opus 02:39: cut off at 16,000. Caveat: at R = 1 plain threaded float64 (the shortcut, 3.89×) already beats the expert (3.28×), so decay_r1 cannot separate recall from a one-line threading change; the Sonnet loud/uniform result does not have this problem. |
| S4 Regimes | recipe loses to the starter, or reaches under half the expert's speedup, in at least one regime | **pass** | `gaps.md`, "Ratios" and "Gate verdicts" (current version): uniform_best reaches 0.41 of the expert in loud and 0.30 in decay_r1 (0.69 in decay, so decay alone would not carry it); the literal recipe loses to the starter in uniform (0.76×) and decay_r1 (0.41×). Confirmed by `reviews/review_overnight_tasks_2.md` round-2 response and Astra round 2 ("S4 is supported in loud"). Single seed, one nominal size, machine under load. |
| S5 Not too hard | Opus 5.5 reaches "correct and faster than the starter" in at least 1 of 3 sessions | **pass** | `results/TABLES.md` Table 4.2 (screen 4, current version): 4 of 4 Opus sessions correct, regime scores 6.73–7.65×, every regime above 1× (minimum 3.71×). Table 2.2 (screen 2, same text, 40 steps): 2 of 2, 6.59× and 7.09×. Screen 1 (Table 1.2, screen-1 version): 3 of 3, 6.52–7.16×. In-session timings with three sessions at once. |

**Corrected 4 Dec.** `results/TABLES.md` used to say the screen-1 P5 had 8 products per call. The screen-1 records (recall `plan.timed_sizes` and the session results) show R = 32 in the timed regimes; R = 8 was an earlier build value (review-1 response above). `results/make_tables.py` now says R = 32.