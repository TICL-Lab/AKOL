# Results so far (4 Dec 2026)

This file is the only place where screening results are interpreted. The data and the computed summaries (medians, ranges, p-values, per-regime gap shares) are in `results/TABLES.md`. Terms are defined in `README.md`, "Words used". Why the design and the tasks look as they do is in `CHANGES.md`.

**In one paragraph.** On a CPU version of three tasks, Opus 5.5 scored above Haiku 5.5 on P5 (mixed-precision sparse matrix-vector product) in every screen that ran it. In screen 4, all four Opus sessions beat all four Haiku sessions. On P7 (sparse triangular solve), Haiku scored below both larger models in screen 4. P6 (charge deposition) showed no clear order. None of this is confirmed: there were 4 or fewer sessions per model and task, three sessions ran at once on one laptop, and there is no correction for multiple comparisons. Nothing has run on a GPU.

## 1. What was run

**Models:**
- `anthropic/claude-haiku-5-5`;
- `anthropic/claude-sonnet-5-5`;
- `anthropic/claude-opus-5-5`.

**Conditions:** CPU, C++, one Apple laptop, with three sessions running at once (one per model).

**Timings:**
- Every number is the in-session `submit` timing (5 interleaved repetitions) of the session's best correct submission. "Best" means the highest regime score.
- None has been re-timed on a quiet machine.
- A session with no correct submission is listed as "fail". It counts as 1.00 in medians, and it ranks lowest in the rank tests.

| Screen | Time (4 Dec) | What was run | Sessions | Steps per session | Harness copy |
|---|---|---|---|---|---|
| 1 | 02:24–06:04 | first versions of P5, P6, P7 | 27 | 40 | working copy at that time |
| 2 | 06:09–08:47 | fixed versions; P7 still had the pipelining hole | 18 | 40 | frozen copy |
| 3 | 08:48–09:50 | P7 with the hole closed | 6 | 40 | frozen copy |
| 4 | 14:07–20:00 | P5 and P7 again, with all review fixes, 4 sessions per model | 24 | 60 | working copy, as committed here |

**Harness copy.** The records do not carry a harness version: their commit field names the repository, not the v2 code. The exact text each agent saw is kept in `archive/task-text-versions/`.

## 2. Main findings, firmest first

1. **P5: Opus above Haiku in every screen that ran P5** (screens 1, 2 and 4).
   - In screen 4, all four Opus sessions (6.7–7.7×) score above all four Haiku sessions (3.5–4.5×).
   - The exact two-sided rank test gives p = 0.029, the smallest value possible at 4 against 4.
   - Sonnet (4.2–7.1×) overlaps both (p = 0.114 against each).
   - This agrees with screens 1 and 2, but it was not named as the main comparison before screen 4.
2. **P7 (hole closed): Haiku below Sonnet and Opus in screen 4.**
   - Haiku scores 0.94–1.37×, Sonnet 1.78–2.21× and Opus 1.90–2.09×. p = 0.029 for each of the larger two against Haiku.
   - Sonnet and Opus are not separated (p = 1).
   - This is exploratory. Screen 3 (2 sessions per model, 40 steps) had put Opus ahead, and screen 4 did not reproduce that.
3. **P6: no clear order.** In screen 2, Haiku (2.0 and 2.1×) was below both other models (2.6–3.3×), but with only 2 sessions per model (p = 0.333 at best). In screen 1 the three overlap. P6 stays in the set as a correctness problem (races, exact sums).

## 3. Where the differences come from, per regime

"Fast" below means a speedup above 3×. For P5, the code of each screen-4 session's best kernel was also read (`results/p5_kernel_reading.md`); nothing was profiled, so the causes named below are read from code, not measured.

**P5, one-product regime (decay_r1).** Here preparing a compressed matrix cannot pay, so the right choice is not to compress.
- In screen 4, Opus is fast there in all 4 sessions (3.7–5.1×), Sonnet in 2 of 4 and Haiku in 1 of 4.
- Share of the Opus–Haiku gap, on a log scale (per-regime tables in `results/TABLES.md`):
  - In screen 2, decay_r1 was the largest part: 42%.
  - In screen 4, it is one of three similar parts: uniform 28%, loud 26%, decay_r1 26%. Then come decay at 18% and tight at 2%. In tight, float64 is the right answer, and the two models are level.
- **The code confirms the decay_r1 account.** The 7 kernels that are fast there skip format selection when there are few products and multiply by the float64 matrix directly. The 5 slow ones run the full selection even for one product. So decay_r1 measures one decision, not kernel quality: among the fast kernels the models overlap (3.7–5.1×).
- **Uniform and loud carry most of the gap, and the code differs there in visible ways.** All four Opus kernels use Arm SIMD instructions with one loop per storage format. Some Haiku kernels use plain loops that branch on the format for every block. Which difference causes the gap has not been measured.
- No kernel reads hidden data, caches results between calls, or special-cases the judge's sizes.

**P7.**
- The gains come from the wide regimes (wide, hubs, wide_r1).
- On deep structures (mesh, chain), the textbook level scheduling loses, and most values stay near the starter: in screen 4, 14 of the 24 mesh and chain values are 0.9–1.3×.
- A serial rewrite reaches 1.88× in chain (`harness/tasks/p7-sptrsv/authoring/gaps.md`). In screen 3, no model reached it. In screen 4, Sonnet got 1.15× there twice, and one Opus session reached 1.94× (a single measurement, taken under load).

**P7 with the hole (screen 2).**
- All three models pipelined solves and beat the expert:
  - Haiku 3.1–3.5×;
  - Sonnet 5.2–6.8×;
  - Opus 5.6–6.1×;
  - the expert of that version 2.32× (`CHANGES.md` §5).
- This exposed a flaw in the task, which was then fixed. These numbers say nothing about P7 itself.

## 4. Other observations

**Experts are not upper bounds.** Agents matched or beat the expert solutions on P5 and P6. Compare the screen tables with `harness/tasks/*/authoring/gaps.md`. Expert times were taken on the same laptop while the tasks were built, with other work running. So "fraction of expert" is not yet usable as a measure.

**Recall** (one call, no tools, no testing; `results/TABLES.md` Table R.1, harness score). **P5 fails gate S3 on this evidence** (the gate results per task are in each `harness/tasks/<task>/authoring/card.md`). With no tools, Sonnet reaches 6.35× in loud, about 0.7 of the expert's gain there. (Haiku also comes close to the expert in decay_r1, but plain threaded float64 already beats the expert there, so that regime cannot separate recall from simple threading.) So P5's result may partly come from memory. P6 and P7 pass S3 for Haiku and Sonnet; Opus was not measured on any task.
- Haiku and Sonnet recover a large part of their P5 result this way: 2.7–4.9×. Their full-session P5 medians are 3.7–4.2× for Haiku and 5.8–7.2× for Sonnet. (Recall uses the harness score, floored at 1; for P5 all values are above 1, so the two compare directly.)
- On P6 and the closed P7, recall stays near the starter (1.0–1.7×).
- Opus mostly cannot be measured this way:
  - 7 of its 9 replies were cut off at the output limit, while still reasoning and before any code. Recall has its own limit: 16,000 tokens until screen 4, then 32,000.
  - 6 of the cut-offs were at 16,000 tokens. At 32,000, one of the two calls was cut off and the other was wrong.

**Step budget.**
- At 40 steps (screens 1–3), 9 of 17 Opus sessions and 7 of 17 Sonnet sessions used every step.
- At 60 steps (screen 4), 3 of 16 Sonnet and Opus sessions used every step, 12 ended at 52–59 steps, and 1 ended at 41.

**One Haiku session did nothing.** Haiku's P7 session 3 in screen 4 submitted the starter unchanged after 30 steps. It is counted as is. Without it, Haiku's other three sessions (0.94–1.37×) are still all below every Sonnet and Opus session (p = 0.057, 3 against 4).

## 5. Limits

- **Multiple comparisons.** Three models make three pairs, and two tasks in screen 4 make six comparisons. At 4 sessions per model, no difference survives a correction for six comparisons.
- **Shared noise.** Three sessions ran at once, so timing noise may be shared between sessions. The rank test assumes it is not.
- **Changing conditions.** Task versions, step budgets and harness copies differ between screens 1–3 and screen 4. In screen 1, the score the agents saw counted a regime slower than the starter as 1.0; the tables recompute screen 1 without that floor, so its agents optimized a slightly different score.
- **Output checks closed after the screens.** Two gaps in the task checks were closed on 4 Dec, after the screens ran (`OPEN_WORK.md`, Done, items 15 and 16):
  - P7 did not check that its last output row equals `x` on the chain rows. With the fixed check, the best submission of each of the 12 screen-4 P7 sessions still passes (correctness only, re-checked on its recorded hidden cases plus 46 fixed cases). The other screen-4 P7 submissions were not re-checked.
  - P6's `sparse` regime had a fixed size; its size is now drawn per call. P6 was not in screen 4. The best submission of each of the 6 screen-2 P6 sessions passes at three sizes off the old fixed one (correctness only). Their screen-2 `sparse` timings were taken at the fixed size and were not re-timed.
- **CPU only.** Nothing here is a GPU result.

## 6. What a confirmatory run needs

- **Primary tests, named before the run.** Use one test per task, for example Opus against Haiku on P5 and on P7. Correct over those two (Bonferroni, α = 0.025 each). Report every other comparison as exploratory, without correction.
- **6 sessions per model and task.** This is a heuristic, not a power analysis. At α = 0.025, 5 against 5 tolerates at most one out-of-order pair (p = 0.016), while 6 against 6 tolerates three (p = 0.015).
- **One session at a time,** on a quiet machine (`SERIAL=1`; see `CONTRIBUTING.md`).
- **60–80 steps.**
- **Re-timing.** Re-time the final kernels with `akol final-batch`.
- **Experts under the same conditions** as the run.
- **Close the open gaps first:** `OPEN_WORK.md` items 1, 6, 7 and 18 (and 11 if a fraction of the expert is reported).
- **Later, the GPU backend.** The central question, whether a higher-level language helps agents more or less as kernels get harder, needs GPUs (`DESIGN.md`).
