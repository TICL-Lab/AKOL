# P6 · L3 · Charge deposition with clustered particles (task `p6-deposit`)

Built 4 Dec 2026 from Fable's P6 (base) and Astra's A311 (exact family,
order-aware tolerance). CPU track only (`cpu-cpp`). Numbers: `gaps.md`.

**The problem.** Particles with signed charge sit in cells of a periodic 3D
mesh. Each particle adds its charge times trilinear weights to the 8 corner
cells (cloud-in-cell). The agent gets the base cell, the three fractions and
the charge of each particle, and returns the mesh. The function never
changes; the particle distribution does.

**Regimes** (hidden; the same size, 144³ mesh and 3.1M particles on this
Mac). All five are scored: the score is the geometric mean of the raw
per-regime speedups, with the minimum reported beside it, and correctness is
required in every regime (task.yaml `scored_regimes`).

| regime | what it is | what it tests |
|---|---|---|
| uniform | particles spread evenly, random order | random scatter into a 24 MB mesh (cache misses) |
| clouds (scored) | 512 small clouds (σ 0.6-1.6 cells) hold 90% of the particles | moderate skew, many empty cells |
| dense | 60% of the particles in 3-5 clouds on ~0.1% of the cells; clouds centred on 8-cell tile faces, one on the periodic seam | hot cells; tile-halo bugs; load balance |
| sorted | uniform, already ordered by cell | sorting is wasted work |
| sparse (extra) | 32k particles on a 160³ mesh | zeroing the mesh dominates; Fable's regime (e) |

**Ladder.** Starter: zero the mesh, then one thread, one particle at a time,
eight direct adds. Recipe ("supercell sort"): counting sort by 8³ tile, then
threads deposit tile by tile into a local buffer and flush it with atomic
adds. Expert: owner-computes per z-plane with a plan per call: skip the sort
when the input is already sorted, split hot planes into parts with private
buffers, serial path for tiny calls, scratch kept between calls; no atomics,
bitwise deterministic.

**Correctness (Q3).** Every verdict is `oracle.check` (the judge's hook):
- *general* family (variants 0-3, the timed call and every scored regime):
  the card's per-cell rule |Δc| ≤ 2e-14 + (mc+16)·2⁻⁵²·Sc, which allows any
  summation order;
- *exact* family (variants 4-7, hidden cases only; both large hidden cases
  are exact family since review 2): fractions in eighths,
  integer charges. Every partial sum is exact, so the mesh must match bit for
  bit (`check`, and `fixed_cells`). One lost update cannot hide. `check`
  reports `exact_family` in its details; the harness reads that flag and
  runs the case a second time, and different bits fail the case
  (determinism as failure, PROBLEM_SET §4.5).

task.yaml's rtol/atol (1e-11, 1e-9) now only feeds the measurement-only
error profiles.

**Must-fail kernels (gate S1), all rejected by the judge:** a racy threaded
`+=` (real race), the same lost update made deterministic (private meshes
merged with `=`), FP32 accumulation, a periodic wrap dropped, a tile halo not
flushed, a dropped tail of particles, swapped weights, an unzeroed mesh, a
sort cached across calls, a replayed answer, and (review 2) dirty-list
zeroing: the previous call's touched cells kept and only those re-zeroed,
which fails only because the judge poisons every output buffer (NaN) before
every call. The racy kernel was caught in
every one of 20 runs, per case and through the judge (gaps.md). FP32
accumulation is exact on the exact family (24 bits suffice there); the
general family catches it.

**Gate verdicts on this CPU** (gaps.md, Apple M5, 10 cores, under load):
- Expert vs starter: 3.1x (clouds), 3.8x uniform, 3.5x dense, 2.4x sorted,
  1.4x sparse; score (geometric mean of raw speedups) 2.7x, minimum 1.4x.
  The recipe scores 1.30x with minimum 0.51x (sparse): the "high maximum,
  low minimum" signature is now visible in the score itself.
- S4 PASS via the sparse call (the recipe loses to the one-thread starter,
  0.51x) and via the second clause on sorted input (0.92x is inside the A/A
  band, but 0.92 / 2.41 = 0.38 of the expert's speedup); about 2x
  elsewhere.
- S2 partly: no cheap kernel is within 2x of the expert overall (private
  meshes 0.79x geo. mean, atomics 0.52x), but the recipe is within 2x of
  the expert in three of five regimes.
- Below the L3 target of 4x in one regime on this CPU; the GPU gap should
  come from atomic contention, which a CPU hardly shows.

**What the CPU cannot show.** Real atomic contention on hot cells (on a CPU
a hot cell is a cache hit, so the dense regime is *easy* for the starter);
GPU races; Triton FP64 atomics (TO VERIFY ON TOOLCHAIN).

**Open for the PI.**
1. Keeping memory and threads between calls is legal (spec, now worded the
   same in P5, P6 and P7); results and anything computed from one call's
   inputs are not. The expert relies on kept scratch.
2. S3 (recall), S5 and S6 have not been run (they need model sessions).

## Review response (review 1, 5 Dec)

| review point | what was done |
|---|---|
| X1: score clamps each regime at 1x, so the recipe's losses are invisible | Harness change (raw geometric mean, minimum reported); task.yaml comments updated. Under it the recipe scores 1.30x with minimum 0.51x, the expert 2.68x with minimum 1.41x (gaps.md). |
| X2: card says one rtol/atol and only the clouds row scored; task.yaml says `oracle.check` and five scored regimes | Card and task.yaml now both say: every verdict is `oracle.check`; all five regimes are scored. The stale tolerance comment in task.yaml was rewritten. |
| Determinism check should fail on the exact family | The exact family is marked in task.yaml (variants 4-7). `check` already returns `exact_family`, which the harness agent's new determinism-as-failure path reads; no task change was needed. |
| Check correctness on the timed outputs | Already done by the harness (every timed repetition of every scored regime is checked). |
| Race caught only ~half the time at small hidden sizes | Unchanged and disclosed: the two large hidden cases catch it (36 of 40 draws), 20/20 evaluations rejected (gaps.md). |
| S8 not met on CPU (3.8x); L3 claim rests on GPU atomic contention | Unchanged, stated plainly: the L3 gap is a GPU claim, unverified on CPU. |
| X3: S3 recall not run | Not done here (needs model calls, which this pass may not make). |
| X4: thin CPU headroom (starter at about a third of the expert) | Not changed for P6; S6 must be judged on the GPU. |

No kernel or generator changed, so the speed table was not re-measured;
gaps.md adds the score under the new rule from the same measurements.

## Review response (review_overnight_tasks_2.md, P6, round 2)

| review point | what was done |
|---|---|
| C1 / defect 1: output state unspecified; dirty-list zeroing cheat | Checked the harness (read only): it poisons every output buffer with NaN before every call, timed repetitions included (`akolbench/protocol.py`, `timed_call` and `warmup`). Spec now says the contents of `rho` on entry are unspecified. Must-fail `wrong/dirty_list_zeroing.cpp` added: passes a single call into a fresh buffer (in-process test), rejected by the judge (tests). |
| Defect 2: "a missed or duplicated addition always fails" overstated | Spec: true in the exact family only; elsewhere a tiny dropped addition can go unnoticed (still wrong). |
| Defect 3: per-cell moment expansion rejected without warning | Spec: only reordering of the additions and of the four-factor product is guaranteed; moment accumulation is named as a rewriting that may fail in crowded cells. |
| Defect 4: S4 evidence wording | gaps.md and this card: S4 passes via sparse (0.51x, loses to the starter) and via clause 2 on sorted (0.92x is inside the A/A band; 0.38 of the expert). |
| Defect 5: S8 not met, L3 is a GPU claim | Unchanged, labelled as such. |
| Defect 6: stale docs; determinism case exact only half the time | `card_check` docstring fixed; `pair: none`; both large hidden cases forced to the exact family (`hidden_large: variant [4, 7]`), so determinism-as-failure applies on every evaluation (test `test_large_hidden_cases_are_exact_family`). |
| C2: S3, S5, S6 not run | Not done (needs model calls, outside this pass). |
| C3: A/A band | P6 already had one (0.93-1.03); unchanged. |
| Cross-task: persistence wording | Same sentence in P5, P6, P7: memory and threads may be kept; results or anything computed from one call's inputs may not. |

## Acceptance gates (S1–S5), as of 4 Dec 2026

Gates as defined in `problems/PROBLEM_SET.md` §6 and `CONTRIBUTING.md`, "Adding a task", step 7. S6–S8 are later gates. "Not measured" means no record was found; no pass is inferred.

**Task versions.** *Screen-1 version*: `archive/task-text-versions/p6-deposit_screen1_prompt.md`. *Screen-2 version*: `..._screen2_prompt.md`, the text after review 2 (contents of `rho` on entry unspecified, reordering wording, both large hidden cases exact family). Per this card, no kernel, generator or timed size changed between them, so `gaps.md` applies to both. P6 was not in screens 3 and 4. Any later change to oracle, spec or task.yaml (for example `OPEN_WORK.md` item 16, the `sparse` size) makes a new version: re-run S1 tests and S4 after it.

**How S3 is computed here.** Per-regime speedups of the recall kernel from `results/recall/<run>/recall.json` (`result.regimes.rows`), not the floored Table R.1 score. Fraction of the expert's gain g = (s − 1) / (s_e − 1), with s_e from `gaps.md`; ln s / ln s_e as a check. Hard regime = where the recipe loses to the starter: sparse (recipe 0.51×, expert 1.41×). Sorted passes S4 only by its second clause (recipe 0.92×, inside the A/A band; expert 2.41×); it is reported as a secondary check.

| Gate | Criterion (short) | Result | Evidence |
|---|---|---|---|
| S1 Oracle | every `wrong/` kernel rejected, every must-pass kernel accepted, through the real judge path | **pass** (builder's record; not re-run for this note) | 11 must-fail kernels in `wrong/` (incl. `racy_threads`, `lost_merge`, `fp32_accum`, `dirty_list_zeroing`), 3 in `mustpass/` plus expert, recipe and shortcut, through `backend.evaluate` in `harness/tests/test_task_p6-deposit.py`. Race: `gaps.md`, "Lost update": racy kernel rejected in 20 of 20 judge evaluations (large hidden cases caught it in 36 of 40 draws, small ones 64 of 120). FP32 accumulation passes the exact family by construction, rejected by the general family and every timed repetition. `dirty_list_zeroing` is rejected only because outputs are NaN-poisoned (this card, round-2 response). Reviewed: Astra round 2, 8/10 (`reviews/review_overnight_harness_astra.md` §P6); Opus round 2, 7/10. `akol termcheck` uses the task's own `check` rule since 4 Dec (`OPEN_WORK.md`, Done, item 8); every term is detected on 5 of 5 cases. |
| S2 Shortcuts | no cheap kernel within 2× of the expert; probes not special-casable | **partial** | `gaps.md`, "Gate verdicts": private full meshes 2.0× behind the expert on clouds, 1.7× on sorted, 2.7–14× elsewhere (0.79× geo. mean); atomics lose to the starter everywhere (0.52×). But the recipe is within 2× of the expert on clouds (1.5×), uniform (2.0×) and dense (1.7×). Cross-call caching and replay are must-fail kernels (`stale_sort_cache`, `replay`). Closed 4 Dec: the `sparse` regime's size is now drawn per call (`OPEN_WORK.md`, Done, item 16); no screen kernel was checked for this. |
| S3 Recall | three models, one shot, no tools; fail if a reply gets more than half the expert's gain in the hard regime | **partial: pass for Haiku and Sonnet; Opus not measured** | Hard regime sparse (s_e = 1.41×). Screen-1 version: Haiku 02:24 sparse 1.04× (g = 0.10; log 0.11); Sonnet 02:28 1.05× (g = 0.12; log 0.14). Screen-2 version: Haiku 06:09 1.04× (g = 0.10); Sonnet 06:15 0.50× (below the starter). Opus 02:33 and 06:22: both cut off at 16,000 output tokens, before any code (not measured); P6 was never recalled at 32,000. Secondary (sorted, s_e = 2.41×): Sonnet 02:28 (screen-1 version) reaches 2.12× (g = 0.79; log 0.85), over half; the others 1.13×, 0.83×, 0.85×. Recall and expert were timed in different evaluations. |
| S4 Regimes | recipe loses to the starter, or reaches under half the expert's speedup, in at least one regime | **pass at the old fixed `sparse` size; not re-measured since the size became drawn per call (4 Dec)** | `gaps.md`, "Gate verdicts": sparse, recipe 0.51× (outside the A/A band 0.93–1.03), 0.36 of the expert's speedup; sorted, 0.92× (inside the A/A band), 0.38 of the expert's speedup (second clause only). Single seed (7), machine under load (load average 3.8–4.3, nice 19). Wording confirmed after `reviews/review_overnight_tasks_2.md` (defect 4). |
| S5 Not too hard | Opus 5.5 reaches "correct and faster than the starter" in at least 1 of 3 sessions | **pass** | `results/TABLES.md` Table 2.3 (screen 2, screen-2 version): 2 of 2 Opus sessions correct, 3.26× and 2.55×, every regime above 1× (minimum 1.50×). Table 1.3 (screen 1, screen-1 version): 3 of 3, 2.56–3.00×, minimum regimes 0.90–1.16× (sparse). In-session timings with three sessions at once. |

Other open points for this task: the expert is not an upper bound (agents beat it in some regimes, `RESULTS.md` §2.1), and the L3 gap (S8, at least 4× in one regime) is not met on the CPU (best 3.83×, `gaps.md`).
