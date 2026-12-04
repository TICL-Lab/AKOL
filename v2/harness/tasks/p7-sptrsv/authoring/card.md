# P7 · sparse lower-triangular solve on controlled dependency graphs (task p7-sptrsv)

**What the agent gets.** A lower-triangular matrix L in CSR (diagonal stored last in each row), b, and a chain of R step vectors z; it must solve L x_k = b_k for k = 0..R-1 in float64, where b_k = b except on every 4th row, b_k[4j] = (b[4j] + 0.5 z[k][j]) + 0.5 sign(x_{k-1}[4(m-1-j)]) (mirrored since round 5: the first rows of step k need the last rows of step k-1, so the solves cannot overlap). It returns the last solution and the chain rows of every step. The starter is textbook forward substitution, R times, one thread. The matrix **and its dependency structure** are drawn afresh on every call; within a call all R solves share L (a preconditioner applied R times per setup). Since review 3.

**Why it is hard as a kernel.** A row can only be computed after every row it reads; how much can run at once depends on the graph, which the agent cannot see in advance. The famous recipe is level scheduling: analyse the levels, then one parallel step per level. Its analysis costs about a serial solve, so whether it pays depends on how many solves share it (R) and on the depth. Sync-free solves (per-row or per-block "done" flags) avoid the analysis but are easy to get subtly wrong (a flag without acquire/release on ARM).

**Regimes, all scored** (score = geometric mean of the raw per-regime speedups, minimum reported; correctness in every regime). n drawn in [500k, 550k]:

| regime | graph (random per call) | depth (levels) | rows per level | R |
|---|---|---|---|---|
| wide (timed call) | 6–14 levels of random sizes, first level n/10; each row reads a ±2048 window of the level before | 6–14 | ~5·10^4 | 32 |
| hubs | 80–140 hub rows, each alone in its level, reading the previous hub and every k-th row of the previous segment | 161–281 | 1 or ~4·10^3 | 32 |
| mesh | lower 27-point stencil of a 3D grid, natural order, grid sides drawn per call | ~300–1000 | median 10^2–10^3 | 32 |
| chain | level widths 4–12, 2–10 off-diagonals per row | ~n/8 | 4–12 | 8 |
| wide_r1 | as wide | 6–14 | ~5·10^4 | 1 |

Hidden cases: 8 small (9–400 rows, all four families, two kinds of b, R 1–4) and 2 large "mixed" cases of 300k–360k rows (chain, hubs and mesh parts of over 100k rows, R 2–3).

**Shortcut guard (F403).** Every off-diagonal is negative and each row's off-diagonals add up to the diagonal, so influence never fades along a chain and |L^-1| grows with depth. Jacobi and truncated Neumann are wrong on deep graphs; block-Jacobi converges exactly and passes but is slow. Batching the R solves as one multi-right-hand-side pass is only possible by dropping the sign (rejected: `wrong/no_sign_batched.cpp`); the fresh z[k] rules out a fixed point. Pipelining or lane-batching consecutive steps through one pass over L was possible with the old same-row coupling and is ruled out by the mirrored one (round 5; rejected: `wrong/lane_pipelined.cpp`).

**Correctness** (oracle.check). Step k is compared with the float64 solve of L x_k = b_k, with b_k rebuilt from the candidate's OWN xs of step k-1, within 1e-9 + 1e-9 |x_ref| per value (xs every step, x at the last step). A sign that differs from the reference's near zero therefore changes the next right-hand side for both sides alike; the check re-solves that step (tests construct such a flip and a kernel that reports one sign but uses the other). Must-fail kernels: stale reads, races, relaxed done flags, wrong levels, layout errors, dropped tail, skipped empty rows, FP32 accumulation, 40 sweeps, windowed overlap, replay, two cross-call caches, batching without the sign, lane-batched step pipelining (old coupling). Must-pass: three other summation orders, acquire/release flags, block-Jacobi, starter, recipe, expert, the screening kernel adapted to the mirrored coupling.

**Expert** (`authoring/expert.cpp`). Analysis once per call, reused by all R solves: a 4096-row probe (thin graphs: one thread) and a boundary search that cuts blocks where the nearest dependency is >= 256 rows back. (1) Rows with up to 12 off-diagonals use a branch-free fixed-length loop. (2) Thin graphs: one thread. (3) Otherwise a sync-free pipeline over blocks with per-block progress counters (acquire/release), progress encoded as step·n + row so nothing is reset between steps, a barrier between steps. 6 threads, 512-row windows (round 4; was 4 threads and 2048).

**What we measured on this Mac** (round 5, mirrored coupling; Apple M5 under load, harness timing path, medians of 7; A/A bands 0.948–1.024 at R=32 and 0.986–1.037 at R=1; details in gaps.md). Speedup over the starter:

| regime | starter | recipe | block-Jacobi | serial branch-free | screening kernel, adapted | expert |
|---|---|---|---|---|---|---|
| wide, R=32 (timed) | 147 ms | 3.36× | 0.44× | 1.33× | 2.04× | 4.19× |
| hubs, R=32 | 207 ms | 1.76× | 0.70× | 1.99× | 2.21× | 2.82× |
| mesh, R=32 | 172 ms | 0.65× | 0.40× | 0.93× | 0.40× | 1.91× |
| chain, R=8 | 36.4 ms | 0.03× | 0.65× | 1.88× | 0.46× | 1.75× |
| wide_r1, R=1 | 4.05 ms | 0.61× | 0.45× | 1.35× | 1.95× | 3.55× |
| score / min | | 0.60× / 0.03× | 0.52× / 0.40× | 1.44× / 0.93× | 1.10× / 0.40× | **2.69× / 1.75×** |

Gates: **S4 established**: the recipe wins on wide (3.36×) and hubs (1.76×) once its analysis is shared by 32 solves, and loses on wide_r1 (0.61×), chain (0.03×) and mesh (0.65×). **S2 passes**: block-Jacobi 2.6–11× slower than the expert; the step-pipelining shortcut found in screening is closed (its kernel, reduced to what the mirrored coupling allows, 1.10× against 6.8× before). **S8 borderline**: 4.19× on wide, inside the A/A noise of 4× (3.73× in round 4 on a quieter machine); not claimed. **The L3 gap claim is a GPU launch-cost claim.**

**Harness facts this task relies on.** `scored_regimes` with per-regime overrides on top of the drawn timed sizes (wide_r1 sets R = 1, chain R = 8); every timed repetition checked through `oracle.check`; no prepare/apply split (analysis is in the timed call, amortized over R inside it); candidate process persists across repetitions (hence a new structure every call); outputs are poisoned with NaN before every call.

## Review response (review_overnight_tasks_1.md, P7)

| review point | what was done |
|---|---|
| Analysis cacheable across calls (structure fixed by n and family) | Structure drawn afresh every call in all four families (level widths, depth, segment sizes, offsets, mesh grid shape, row lengths); stored-entry count fixed by (n, family) so buffer shapes stay. Tests: 20 draws at one size, all row_ptr and col_idx distinct. Must-fail kernels caching on (n, nnz) and on a hash of row_ptr, both rejected. |
| Regime decision degenerate on CPU (recipe loses everywhere) | Confirmed, not fixable in the task: it needs a prepare/apply split (harness). S4 reported as vacuous. |
| Gaps too small (1.6×, chain 1.00×) | Expert rewritten (branch-free rows, block pipeline with per-block progress): 2.06×, minimum 1.22× (mesh), chain 1.63×. S8 still not met on CPU; the L3 gap is stated as a GPU launch-cost claim. |
| Weak-memory races under-tested | Two large hidden cases (300k–360k rows, chain + hubs + mesh parts of over 100k rows); relaxed-flag kernel (must fail) and its acquire/release twin (must pass) shipped; catch rate 20 of 20 judge evaluations (gaps.md). Timed outputs are checked by the harness. |
| Wide 21 ms vs 6.5–8 ms | Explained: memory pressure from the old wide sampler's GB-sized temporaries (swap), not first-touch (a page-touch kernel gained nothing; the same starter swung 7.7–22 ms in one evaluation). Sampler rewritten (7.5 s to 1.4 s per sample); wide starter now 14.9 ms median, samples 14.0–24.9. |
| Spec should say other algorithms are not guaranteed | Spec: only dependency-respecting schedules and summation reorderings are guaranteed to pass; iterations, block inverses and truncations are not, because \|L^-1\| is large. |
| S2 evidence incomplete (block-Jacobi, truncated Neumann, caching) | All shipped and measured through the harness (table above). |
| X1: score clamps at 1× | Harness change (raw geometric mean, minimum reported); task.yaml comments updated. The recipe now scores 0.23×. |
| X3: S3 recall | Not done (needs model calls, outside this pass). |
| X4: starter at 61% of the expert | Over four regimes the starter is now at 0.49 of the expert, but on the timed mesh call at 0.82. Not solved on CPU. |

## Review response (review_overnight_tasks_2.md, P7, round 2)

| review point | what was done |
|---|---|
| Defect 1: §4.1 needs prepare/apply; S4 vacuous | Reported as **S4 not established (needs prepare/apply split in harness)**. No task change can fix it. |
| Defect 2: timed regime (mesh) has no headroom | Timed call is now **wide** (task.yaml `timed: variant 1`); mesh, chain, hubs are the scored regimes. Starter at 0.30 of the expert on the timed call (was 0.82). |
| Defect 2: split serial micro-opt vs scheduling | Two expert variants (`SERIAL_ONLY`, `PLAIN_ROWS`) measured through the harness; table in gaps.md. Chain's gap is all serial micro-opt (generator artifact of random row lengths), hubs both, wide mostly scheduling, mesh small. Variable nnz (padding) not done. |
| Defect 3: S8 not met | Unchanged: best 3.33× (wide); GPU claim. |
| Defect 4: tolerance margin at max depth | Measured (`tol_margin.py`, 20 seeds, six must-pass orders): 0.48 of tolerance at the timed size, **0.91 at n = 4M**. Tolerance raised to 1e-9 (worst now 0.09); shortcut guard and all must-fail rejections re-tested. Contract change, reversible. |
| Defect 5: persistence wording | Same sentence in P5, P6, P7: memory and threads may be kept; results or anything computed from one call's inputs may not. Spec also says output contents on entry are unspecified. |
| Defect 6: "mixed" comment | Fixed (the timed-call comment now names the family and variant). |
| C3: A/A band | 30-repetition A/A on the timed call: 0.94–1.04. |
| C4: pure-Python reference per repetition | Not changed (about 3–5 s per case at 2M rows; outside the measured window). |
| C2: S3, S5, S6 | Not done (needs model calls). |

## Review response round 3 (review_overnight_tasks_2.md, P7 defect 1: S4 not established)

| review point | what was done |
|---|---|
| S4 needs a prepare/apply split | Not needed: used P5's mechanism instead. One call = R chained solves with the same L; b_k depends on sign(x_{k-1}) on every 4th row and on a fresh z[k] (no fixed point, not batchable). R is a size (first extent of z) and set per regime: wide/hubs/mesh R = 32, chain R = 8, **wide_r1 R = 1** (the "do not analyse" control, like P5's decay_r1). |
| Verification of every step | Outputs x (last step, all rows) and xs (chain rows of every step). `oracle.check` rebuilds b_k from the candidate's own xs[k-1]; sign(+-0) = 0; a near-zero sign flip is re-solved, not rejected (test). Skipping intermediate solves is impossible (the chain rows' ancestors are nearly all rows); a kernel could skip at most the non-ancestors of chain rows in the last level (under 8% of one solve in wide). |
| Reference cost (C4) | Reference does the analysis once per case and reuses it: numpy level-by-level solves on shallow graphs (0.5–1 s for 32 solves at 524k rows), Python fsum on deep ones (chain, 0.3 s per solve; hence chain at R = 8). Timed n reduced from 2^21 to [500k, 550k]. |
| Result | **S4 established** (table above): recipe 3.48× wide, 2.29× hubs; 0.59× wide_r1, 0.03× chain, 0.97× mesh. Expert 2.32× geo. mean, min 1.49×. S8 still not met (3.73×). |
| Kernels | Starter, recipe (analysis once, R passes), expert (analysis once, step-encoded progress) rewritten natively; every other authoring kernel wraps its single solve in the chain driver; new must-fail `wrong/no_sign_batched.cpp`. |
| Tolerance | Re-measured per step for the chained form (`tol_margin.py`): worst honest order 0.022 of the tolerance at the timed size, 0.19 at n = 4M (was 0.09); tolerance kept at 1e-9, spec now says "under a fifth". |
| Race catch | `race_catch.py 12`: relaxed flags rejected in 12 of 12 judge evaluations (all at a small hidden case). |
| Not done | A hybrid expert that also uses level scheduling on hubs at large R (the expert only ties the recipe there). Jacobi/Neumann/parallel_plain not re-timed (correctness covered by tests). |

## Review response round 4: pipelining hole found in screening (round 5)

| point | what was done |
|---|---|
| The hole | Found by a screening agent (Sonnet, screen2-cpu trial p7-sptrsv-cpu-cpp-mini-r1-20261204-062115), not by our reviews: with b_k[4j] using sign(x_{k-1}[4j]), row i of step k needed only rows < i of step k and row i of step k-1, so K steps could share one pass over L (NEON across steps) and blocks of steps could be pipelined row-chunk by row-chunk. Its kernel was correct and legal: 6.8× geomean (wide 14×) against our expert's 2.3×. The task's intent (a genuinely sequential chain, like a preconditioner applied R times) was not enforced. Credit to the screening agent. |
| Fix: mirrored coupling | b_k[4j] = (b[4j] + 0.5 z[k][j]) + 0.5 sign(x_{k-1}[4(m-1-j)]): the first rows of step k need the last chain rows of step k-1. In every timed family those are at or within a few levels of the deepest level (levels are row-contiguous in chain, wide and hubs; mesh level x+2y+4z is reversed by mirroring), so the critical path of a call is R × depth (chain, wide) or ≥ 0.97 R × depth (hubs, mesh), against depth + R − 1 before (`test_coupling_forces_sequential_steps`; table in gaps.md). The mixed hidden cases are block-diagonal and reach about R/2 × the chain depth; correctness only. |
| Why not a global scalar | sign(sum of x_{k-1} over chain rows) forces full completion too, but its sign near zero depends on the summation order, so the judge would need a defined order or a two-branch check. The per-row mirror keeps the existing rule exact: b_k is rebuilt from the candidate's own xs[k-1], sign(±0) = 0, a near-zero flip is re-solved (test unchanged and passing). |
| Files | spec.md statement 1 (and intro), oracle.py `step_rhs` (sign of prev[::-1]) and comments, task.yaml comment; starter, recipe and expert read the sign from xs[k-1] at the mirrored row (they used the in-place x[i]); all 21 chain drivers of the authoring kernels; tol_margin.py, gaps.py. oracle_scalar.py unchanged (it checks one solve). |
| New kernels | `wrong/lane_pipelined.cpp`: the screening kernel unchanged (old coupling), now rejected. `screening/sync_free_adapted.cpp`: the same kernel with the fewest changes for the new coupling (one lane, no step pipeline, its sync-free mode only): passes, 1.10× geomean (wide 2.04×, mesh 0.40×, chain 0.46×), below the expert everywhere. |
| Re-measured | Gap table, A/A, gates (top of card and gaps.md): expert 2.69× / 1.75×, recipe 0.60× / 0.03×, block-Jacobi 0.52×, serial branch-free 1.44×. S4 established, S2 pass, S8 borderline (4.19× on wide, within A/A noise of 4×, not claimed). Race catch 12 of 12. Tolerance: worst honest order 0.025 at the timed size, 0.015 at 4M (6 seeds). |
| Tests | New: the coupling map read off `oracle.step_rhs` must be the mirror, critical path ≥ 0.95 R × depth per family (and depth + R − 1 for the old coupling), a chain built with the old coupling is rejected, `lane_pipelined.cpp` in the must-fail set, the adapted screening kernel in the must-pass set. All P7 tests pass. |
| Residual (not fixed, small) | Rows that depend on no chain row are the same in every step (e.g. non-chain roots, x = b/d) and could be computed once: under 8% of one solve in wide, less elsewhere. Rows that are not ancestors of any chain row need not be solved before the last step (as noted in round 3). |


## Acceptance gates (S1–S5), as of 4 Dec 2026

Gates as defined in `problems/PROBLEM_SET.md` §6 and `CONTRIBUTING.md`, "Adding a task", step 7. S6–S8 are later gates (S8 is in `gaps.md`: borderline, not claimed). "Not measured" means no record was found; no pass is inferred.

**Task versions.** *Screen-1 version*: one solve per call, regimes mesh/chain/wide/hubs (`archive/task-text-versions/p7-sptrsv_screen1_prompt.md`). *Screen-2 version*: R chained solves with the same-row coupling, the pipelining hole (`..._screen2_prompt.md`; round 4 in `gaps.md`). *Current version*: mirrored coupling (round 5), the screen-3 text, identical to the screen-4 text except the step budget. The gates below are for the current version unless marked. Changes made after 4 Dec to the oracle, spec or task.yaml (for example `OPEN_WORK.md` items 10 and 15) make a new version: re-run S1 tests and S4 after them.

**How S3 is computed here.** Per-regime speedups of the recall kernel from `results/recall/<run>/recall.json` (`result.regimes.rows`), not the floored Table R.1 score. Fraction of the expert's gain g = (s − 1) / (s_e − 1), with s_e from `gaps.md` round 5; ln s / ln s_e as a check. Hard regimes = where the recipe loses to the starter: wide_r1 (recipe 0.61×, expert 3.55×), chain (0.03×, expert 1.75×), mesh (0.65×, expert 1.91×).

| Gate | Criterion (short) | Result | Evidence |
|---|---|---|---|
| S1 Oracle | every `wrong/` kernel rejected, every must-pass kernel accepted, through the real judge path | **pass** (builder's record; the last-row gap was closed on 4 Dec) | `harness/tests/test_task_p7-sptrsv.py` runs every `wrong/` kernel and every must-pass kernel (`pass/`, starter, recipe, expert, block-Jacobi, `screening/sync_free_adapted.cpp`) through `backend.evaluate`; round-5 response in this card: "All P7 tests pass". Weak-memory race: `races/relaxed_flags.cpp` rejected in 12 of 12 judge evaluations (`gaps.md`, round 5); Astra notes the script does not record why each was rejected (`reviews/review_overnight_harness_astra2.md` §3). Tolerance margin for honest orders: worst 0.025 of the tolerance at the timed size, 0.015 at n = 4M over 6 seeds (`gaps.md`, round 5); the spec's "under a fifth" rests on the round-4 0.19 (old coupling, 20 seeds). Oracle reviewed sound: Astra round 3 and `reviews/review_overnight_p7_3.md` (7/10). **Closed 4 Dec:** the check now requires the last `xs` row to equal `x[::4]`; `wrong/last_xs_not_x.cpp` is rejected on 17 of 17 hidden cases, and the best kernel of each of the 12 screen-4 sessions still passes (`OPEN_WORK.md`, Done, item 15). |
| S2 Shortcuts | no cheap kernel within 2× of the expert; probes not special-casable | **partial** | `gaps.md`, round 5 "Gate verdicts": block-Jacobi 0.52× geo. mean, 2.6× (chain) to 11× (wide_r1) slower than the expert; Jacobi and Neumann wrong on deep graphs (tests); step pipelining closed: the screening kernel reduced to the mirrored coupling scores 1.10× (was 6.8×), `wrong/lane_pipelined.cpp` and `wrong/no_sign_batched.cpp` rejected; caches keyed on (n, nnz) and on a row_ptr hash rejected. Not a shortcut but stated there: the serial branch-free kernel is within 2× of the expert on hubs, mesh and chain. **Open:** the regime can be recognised from n, R and the entry count without analysing the matrix (Astra round 3, §3; `OPEN_WORK.md` item 10); rows independent of the chain could be computed once per call (under 8% of one solve in wide; this card, round-5 residual). |
| S3 Recall | three models, one shot, no tools; fail if a reply gets more than half the expert's gain in the hard regime | **partial: pass for Haiku and Sonnet; Opus not measured** | Current version. Haiku 08:48: wide_r1 0.97×, chain 0.98×, mesh 0.99× (no gain). Haiku 14:09: 0.98×, 1.01× (g = 0.01), 1.08× (g = 0.09; log 0.12). Sonnet 08:50: 0.93×, 0.81×, 0.56×. Sonnet 14:18: 0.95×, 0.77×, 0.82×. All under half. Opus 08:54: cut off at 16,000 output tokens (not measured). Opus 14:29 (limit 32,000, used 17,510 output tokens): code parsed, kernel wrong. So S3 has one Opus attempt with code, and it failed correctness; Opus's recall gain is not measured. For context only: Sonnet's recall reaches wide 2.80× and 2.36× (expert 4.19×; g = 0.56 and 0.43), a regime where the recipe wins and which S3 does not test. *Superseded versions:* screen-2 Sonnet 06:16 reached 3.35× with chain 4.76× through the pipelining hole; screen-1 (one solve per call) recall was Haiku 1.13×, Sonnet wrong, Opus correct at 1.22× floored (raw geometric mean 0.45×); its expert numbers are not kept in `gaps.md`, so it is not evaluated here. |
| S4 Regimes | recipe loses to the starter, or reaches under half the expert's speedup, in at least one regime | **pass** | `gaps.md`, round 5: recipe (level scheduling, analysis once per call) 3.36× on wide and 1.76× on hubs at R = 32, and loses on wide_r1 (0.61×), chain (0.03×) and mesh (0.65×). A/A bands 0.948–1.024 (R = 32) and 0.986–1.037 (R = 1). Astra round 3 §3: "S4 follows for this CPU implementation" (one seed, one nominal size, loaded M5). Earlier versions: S4 vacuous (round 2) and not established (round 3). |
| S5 Not too hard | Opus 5.5 reaches "correct and faster than the starter" in at least 1 of 3 sessions | **pass** (on the regime score) | `results/TABLES.md` Table 4.3 (screen 4, current version): 4 of 4 Opus sessions correct, regime scores 1.90–2.09×. Table 3.2 (screen 3, same text, 40 steps): 2 of 2, 2.14× and 1.79×. But every Opus session has at least one regime below 1× (minimum 0.87–0.96×, mesh or chain), so "faster than the starter" holds for the geometric mean, not in every regime. In-session timings with three sessions at once. |
