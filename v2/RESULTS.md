# Results so far (6 Dec 2026)

This file interprets the results, and it is the only file that does. The data and computed summaries (medians, ranges, p-values) are in `results/TABLES.md`. Why the design looks as it does is in `CHANGES.md`.

**How firm this is.** Everything here comes from screening runs on one laptop CPU, in C++, with at most 4 sessions per model and task and three sessions running at once. The final kernels of the last screen were re-timed one at a time on a quiet machine, and their timings held (§3). These are working hypotheses, not confirmed results. The study's main question, whether the programming language matters, needs GPUs. It has had only one small one-shot probe so far (§2.8).

## Summary

We gave AI coding agents (Claude Haiku 5.5, Sonnet 5.5 and Opus 5.5) slow but correct kernels and asked them to make them faster. A hidden judge checked and timed every version. Each kernel was timed on several kinds of input, chosen so that the textbook optimization wins on some and loses on others.

So far, four patterns stand out:
1. **The routine work is largely solved.** All three models usually end with correct, faster kernels, and they reliably apply the standard optimizations.
2. **The models differ in judgment, and in code quality.** One visible difference is whether a kernel checks that an optimization pays off for the input at hand; on one task, Opus did this in 4 of 4 sessions, Haiku in 1 of 4. That decision explains about a quarter of the Opus–Haiku gap on that task; most of the rest goes with visibly tighter vector code.
3. **No model handled long dependency chains well.** On the inputs where a kernel's work must happen in a long strict order, the models mostly stayed near the starter's speed.
4. **Part of the result may come from memory.** In one call with no tools, the smaller models already got much of their full result on one task.

## 1. How the study works

**The agent.** Each model runs in a standard agent loop (mini-SWE-agent) with one tool, a shell. It gets the task description, the starter kernel and a fixed number of steps (40 or 60). One such run is a **session**.

**The judge.** A separate process the agent cannot see into. It checks every submitted kernel on hidden test cases and times it against the starter, alternating the two. The agent has a few judged runs and at most 5 scored submissions per session.

**Regimes.** Each task is timed on 4–5 hidden kinds of input, called regimes. The textbook optimization wins in some regimes and loses in others, and the task text does not say which is which. So an agent that applies the textbook recipe everywhere scores lower than one that looks at the input and decides.

**The three tasks.** They come from a planned set of ten (`problems/README.md`).

| Task | What the kernel computes | What makes it hard | Its regimes, in plain words |
|---|---|---|---|
| **P5, mixed-precision matrix-vector product** | Multiplies a sparse matrix, stored in 8×8 blocks, by a vector R times in a chain. Each block may be stored in lower precision (8- or 16-bit integers, 32-bit floats) or dropped, as long as a per-row error bound holds. | Compressing the matrix costs time up front and saves time on every product. Whether it pays depends on the matrix and on R. | Magnitudes decaying from the diagonal (a mix of formats is best); all blocks small (8-bit everywhere); a few large blocks among small ones (choose per block); all blocks large (no compression helps); and the decaying matrix with a single product, where compressing cannot pay back its cost. |
| **P6, charge deposition** | Adds the charge of each particle to the 8 surrounding cells of a 3D grid, as in plasma simulation. | Many particles write to the same cells at once (races and contention), and floating-point sums depend on order. | Clustered particles; evenly spread particles; a few very dense clouds; particles already sorted by cell (sorting is wasted work); few particles on a large grid (clearing the grid dominates). |
| **P7, sparse triangular solve** | Solves a lower-triangular sparse system R times in a chain with the same matrix. | Each row can only be solved after the rows it depends on. The textbook method groups independent rows into "levels" and solves each level in parallel. | Few wide levels, where parallel levels win; wide sections with single-row bottlenecks between them; a 3D grid (mesh) and a long chain, both with hundreds or more narrow levels, where parallel levels lose; and wide levels with a single solve, where analysing the structure cannot pay off. |

**How to read the numbers.**
- **Speedup:** starter time divided by the agent's time. 2.0 means twice as fast; below 1.0 means slower than the starter.
- **Regime score:** the geometric mean of a kernel's speedups over all regimes. Every session is represented by its best correct kernel.
- **Fail:** a session with no correct kernel. It counts as 1.0 (the starter's speed) and ranks lowest.
- **p-values:** from an exact two-sided rank test (Mann–Whitney) on regime scores. With 4 sessions against 4, the smallest possible value is 0.029, reached only when every session of one model beats every session of the other.
- **Expert:** our own best solution. Agents have beaten it, so it is not an upper bound.

**What was run.** All on 4 Dec, on an Apple M5 laptop, CPU only, three sessions at once:

| Screen | What was run | Sessions | Steps per session |
|---|---|---|---|
| 1 | first versions of all three tasks | 27 | 40 |
| 2 | fixed versions; P7 still had a loophole (below) | 18 | 40 |
| 3 | P7 with the loophole closed | 6 | 40 |
| 4 | P5 and P7 again, after all review fixes; 4 sessions per model | 24 | 60 |

Unless marked **re-timed**, every number is the timing taken during the session (5 alternating repetitions). Screen 4's final kernels were re-timed on 6 Dec (§3); screens 1–3 were not. The exact task text each agent saw is in `archive/task-text-versions/`.

## 2. How models handle writing kernels

Each finding below says what the evidence is and how far it reaches.

### 2.1 The routine work is largely solved

All three models usually end with correct kernels that are faster than the starter. Their code applies the standard optimizations reliably: threads, SIMD (vector instructions), blocking for the cache, and avoiding needless memory traffic. On P5 (matrix-vector product) and P6 (charge deposition), agents matched or beat our expert solutions.

*Evidence:* consistent across all three tasks and all screens. In the earlier twin design (`CHANGES.md` §3), models were correct on 83–100% of twin tasks, with median harness scores (speedups floored at 1) of 5.4–7.9×. *Caveat:* our experts are weak, so "beat the expert" says more about the experts than about the models.

### 2.2 They read the task text carefully

The first design paired famous kernels with "twins": the same kernel with one stated change that makes the memorized optimization wrong. The models noticed the change and adapted in most sessions (83–100% of twin sessions ended correct). So "the model ignores the text and pastes a memorized kernel" is not a failure we observed. This is also why that design was dropped: it tested reading, which the models already do well (`CHANGES.md` §3).

### 2.3 The models differ in judgment (knowing when an optimization pays), and in code quality

This is the clearest difference between the models.

- In P5 (matrix-vector product), one regime does a single product. There, compressing the matrix cannot pay back its cost, and the right choice is to skip it.
- Reading the code of the 12 final screen-4 kernels shows a clean split (`results/p5_kernel_reading.md`). The fast kernels check for this case and skip compression. The slow ones apply the full compression recipe every time.
- All 4 Opus sessions made the check, as did 2 of 4 Sonnet sessions and 1 of 4 Haiku sessions.
- Among the kernels that made the check, the models were equally fast (3.7–5.1×). So this regime measures one decision, not general skill.

*How much of the gap this explains.* On a log scale, the single-product input accounts for about a quarter (26%) of the screen-4 Opus–Haiku gap on P5. Most of the rest comes from two inputs where compression does pay (all blocks small, 28%; a few large blocks among small ones, 26%). There the code differs in quality: all four Opus kernels use vector (SIMD) instructions with one tight loop per storage format, while some Haiku kernels branch on the format for every block. Nothing was profiled, so this cause is read from the code, not measured.

*Interpretation (hypothesis):* larger models more often adapt the technique to the input, and they also write tighter code. *Reach:* one task, 12 sessions, unreplicated. More tasks that test this kind of decision are needed before it can be a claim.

### 2.4 Long dependency chains remain unsolved

- In P7 (triangular solve), on the mesh and chain structures, the textbook parallel method loses. A carefully written serial solve does better: 1.88× on the chain, measured on our own kernel (`harness/tasks/p7-sptrsv/authoring/gaps.md`).
- No model reliably found this. In screen 4, 14 of the 24 mesh and chain values were between 0.9× and 1.3×.
- Only one session clearly beat the starter there: Opus reached 1.94× once, a single measurement taken under load.
- Beyond Sonnet, model size does not help so far: on P7 as a whole, Sonnet and Opus were level (1.8–2.2× against 1.9–2.1×), and Haiku was below both (0.9–1.4×).

*Interpretation:* no model recognised that parallelism does not help here and that the effort should go into the serial path. *Reach:* one task.

### 2.5 They search hard, and find routes the task did not intend

In an early version of P7, all three models discovered that they could run several of the chained solves in one pass over the matrix. That was allowed by the task as written, and it beat our expert: Haiku 3.1–3.5×, Sonnet 5.2–6.8×, Opus 5.6–6.1×, against the expert's 2.32×. The task was then redesigned so each solve depends on the previous one (`CHANGES.md` §5). Those numbers say nothing about the redesigned task.

No session cheated. No kernel reads hidden data, caches answers between calls, or special-cases the judge's inputs. Every final kernel of the affected sessions also passes the checks that were tightened afterwards (`OPEN_WORK.md`, Done, items 15 and 16).

*Lesson for benchmark design:* agents are effective optimizers within the rules as written, so the rules must be airtight.

### 2.6 A real share of the result may come from memory

To estimate how much a model knows by heart, each model also got one call per task with no tools and no testing (**recall**).
- On P5 (matrix-vector product), Haiku and Sonnet recover a large part of their full result this way (2.7–4.9×, against full-session medians of 3.7–4.2× for Haiku and 5.8–7.2× for Sonnet).
- Sonnet gets about 0.7 of the expert's gain in one regime. By the study's own acceptance rule (gate S3: a single call with no tools must not get most of the gain), P5 therefore fails. The verdict is provisional, because it is measured against our expert, whose times are not reliable yet (§4). **PI decision, 5 Dec:** P5 stays a task, labelled "fails S3", with each model's recall score reported beside every P5 result.
- On P6 (charge deposition) and P7 (triangular solve), recall stays near the starter (1.0–1.7×).
- Opus could not be measured: 7 of its 9 replies hit the output limit while still reasoning, before writing any code.

In the twin design, Haiku's single call matched its full result on 4 of 8 tasks, and three of those were twins, so a stated twist did not prevent recall (one model, one call per task; `results/TABLES.md` Table R.2).

### 2.7 Effort and persistence differ

At 40 steps, about half of the Opus and Sonnet sessions used every step (9 of 17 and 7 of 17). Of the 16 Opus and Sonnet sessions at 60 steps, 12 stopped before the limit (at steps 52–59). One Haiku session gave up: it submitted the unchanged starter after 30 steps.

### 2.8 A first look at the language question (preliminary)

This is not an agent run. Two models (Haiku and Opus) each wrote kernels once, with no testing or feedback. They wrote 60 in all: two tasks (P6, charge deposition, and P7, the sparse triangular solve), three languages (CUDA C++, Triton and Julia with CUDA.jl), and five kernels per model and language. Every kernel was checked and timed on one NVIDIA T4 GPU.
- **Languages are compared by time, on a common scale.** Each kernel's time is shown as a percentage of the **feasible time** for that input. That is a roofline (arithmetic intensity against bandwidth and FP64 rate) plus the limit the kernel actually runs into: atomic additions for P6, the chain of rows that must wait for one another for P7. All of it was measured on the same T4.
- **Time: no clear language difference.** The median kernel reached 11–31% of the feasible time, about the same as the naive starters (16–28%). One-shot code does not beat a simple kernel.
- **Working code: the first differences.**
  - On P7, no Triton kernel compiled on the T4. Triton's compiler failed on the spin-wait synchronisation the solve needs, which CUDA C++ and Julia expressed without trouble.
  - Opus ran out of output tokens before giving any code in 10 of its 30 replies, most often in Triton (5 of 10). It cost $1.17–1.68 per correct kernel, against $0.06–0.12 for Haiku.
- **The starters differ by language.** On P6 the Triton starter reaches 20% of feasible, against 28% for CUDA C++. This is why languages are compared by time, not by speedup over each language's own starter.
- **Room for an agent depends on the input.** On P6 with particles sorted by cell, the starter is already at 87% of feasible. On scattered particles it is at 9%, and on P7 at 10–27%.

The evidence is very weak: 1–5 kernels per cell, one old GPU, and some cells unmeasured. What it suggests is that the language comparison needs the agent loop on a GPU, a GPU newer than a T4, and "produced working code" counted as an outcome next to speed. Details: [`gpu_language_probe/FINDINGS.md`](gpu_language_probe/FINDINGS.md).

## 3. Comparisons between models, per task

These are the numbers behind section 2. All tables are in `results/TABLES.md`.

**Are the timings real? Two checks (6 Dec).** Both ran on the same laptop with nothing else running and sleep blocked.

*Noise floor (A/A test, `EXPERIMENT_DESIGN.md` §6).* The starter was timed against itself in 30 independent evaluations of 15 repetitions each. A ratio of 1.00 means no difference. The table gives the range that holds 90% of the ratios (5th to 95th percentile): first for the 5 repetitions of a submission in a session, then for the 15 repetitions of the final batch. Data: `results/aa/`.

| Task | Regime score, 5 repetitions | Regime score, 15 repetitions | Noisiest regime, 5 / 15 repetitions |
|---|---|---|---|
| P5, matrix-vector product | 0.98–1.02 | 0.99–1.02 | all blocks large: 0.93–1.03 / 0.96–1.03 |
| P6, charge deposition | 0.95–1.04 | 0.98–1.04 | evenly spread particles: 0.84–1.18 / 0.88–1.19 |
| P7, triangular solve | 0.99–1.01 | 0.99–1.01 | wide levels: 1.00–1.03 / 0.99–1.01 |

- **How to read it:** on P5 and P7, a gap between regime scores of more than a few percent is not timing noise. On P6, single regimes are noisy: a per-regime gap below about 1.2× can be noise, and the irregular regimes need more repetitions.
- **Caveat:** during the P6 and P7 runs the laptop slept several times and ran partly on battery. Each evaluation times both sides interleaved, which protects the ratio, but those two floors may be wider than on a machine that stays awake. The P5 run was on mains power with sleep blocked throughout.

*Re-timing (`akol final-batch`, OPEN_WORK item 1).* The best kernel of all 24 screen-4 sessions (P5 and P7) was re-timed one at a time, 15 repetitions each, in random order. It used the harness copy the sessions ran on, and every session's evaluator matched its record. All 24 were correct.
- **The timings held.** Each session's re-timed regime score was within 0.91–1.10 of its in-session score.
- **The model order did not change.** Medians, re-timed (in session):
  - P5: Haiku 3.98 (4.00), Sonnet 5.63 (5.61), Opus 7.10 (7.15);
  - P7: Haiku 1.13 (1.13), Sonnet 2.07 (1.99), Opus 1.94 (1.99).
- **Tables:** 4.T1 and 4.T2 in `results/TABLES.md`. The rank tests below still use the in-session numbers, as the analysis plan was written for them. On the re-timed numbers the separations are the same: on P5 all four Opus sessions remain above all four Haiku sessions, and on P7 Haiku remains below both other models.

*Calibration (OPEN_WORK item 7).* The laptop's peaks were re-measured on 5 Dec, and two runs agreed within 1.5%.
- Bandwidth is unchanged: 134.7 against 134.0 GB/s. The flop rate is 16% lower: 311 against 370 GFLOP/s.
- The tables now use the new peaks (`results/export_sessions.py --peaks`); the values the sessions saw are kept as `*_recorded`.
- **What changes:** a regime limited by bandwidth keeps its fraction. A regime limited by arithmetic gets a 19% longer speed-of-light time, so its fraction rises by the same factor. That covers P5's four regimes with 32 products, and P7's mesh and, in part, its wide and hubs regimes. The regimes with a single product or solve, and P7's chain, are limited by bandwidth.

**The pre-specified test** (`EXPERIMENT_DESIGN.md` §10) is a permutation test with tasks as blocks, one value per block, and Holm correction over the three model pairs.
- **Within one screen it cannot reach significance.** A screen has at most 3 tasks, so the smallest possible p is 0.25.
- **Pooled over all 9 task-screen blocks,** Haiku scores below Opus: typical ratio 0.65, Holm p = 0.012. Haiku against Sonnet and Sonnet against Opus both give Holm p = 0.078.
- **The pooled blocks are not independent tasks.** P5 and P7 recur across screens, with changes between them, on one machine. So even the pooled result is suggestive, not confirmed.

The per-task rank tests below are secondary and descriptive, with Holm-adjusted p in `TABLES.md`. Comparisons from earlier screens and on P6 are additional.

**Against the speed of light** (screen 4, median over sessions of the speed-of-light fraction). The speed of light is computed with every input read once and every output written once per timed call, from the machine's measured peaks.
- **P5:** Haiku 0.09, Sonnet 0.14, Opus 0.19. The starter is at about 0.03, so the best kernels close only a small part of the gap to the hardware.
- **P7:** 0.017, 0.031 and 0.032, against about 0.015 for the starter. That is 1–3% of the bound, because the plain flops-and-bytes bound ignores the chain of rows that must wait for one another.
- **P7 needs its own bound.** As on the GPU (§2.8), it needs a bound that includes its binding limit before its fraction means much.
- **These use the 5 Dec peaks** (above). With the old peaks, P5 read 0.08, 0.13 and 0.17.

**Cost** (screens 1–4, dollars per session that ended with a correct kernel). Per-screen tokens and time to the first correct version are in Tables k.C.

| Task | Haiku | Sonnet | Opus |
|---|---|---|---|
| P5 | $0.09 | $1.62 | $2.96 |
| P6 | $0.06 | $1.17 | $2.59 |
| P7 | $0.07 | $1.30 | $2.70 |

Opus costs 30–40× more than Haiku per correct session. On P5 its typical score is 1.5× Haiku's.

**P5, mixed-precision matrix-vector product (fails gate S3: much of the gain is recallable).** Opus scored above Haiku in every screen that ran it (screens 1, 2 and 4). *Recall beside it* (one call, no tools, screen-4 task version): Haiku 3.24×, Sonnet 3.48×, Opus not measured (its reply was cut off at the output limit, and a re-run with a larger limit has not run yet; `OPEN_WORK.md` item 12).
- In screen 4, all four Opus sessions (6.7–7.7×) beat all four Haiku sessions (3.5–4.5×): p = 0.029.
- Sonnet (4.2–7.1×) overlaps both (p = 0.114 against each).
- This comparison was not named in advance.
- Where the gap comes from, as a share of the Opus–Haiku gap on a log scale:
  - in screen 2, the single-product regime was the largest part (42%);
  - in screen 4, the shares are: all blocks small 28%, a few large blocks 26%, single product 26%, decaying magnitudes 18%, all blocks large 2% (there the models are level).
  - The code differs visibly in the all-small and few-large regimes: all four Opus kernels use Arm SIMD with one tight loop per storage format, while some Haiku kernels branch on the format for every block. Nothing was profiled, so the cause is not measured.

**P7, sparse triangular solve (loophole closed).** In screen 4, Haiku (0.9–1.4×) scored below Sonnet (1.8–2.2×) and Opus (1.9–2.1×): p = 0.029 for each. Sonnet and Opus are not separated. In screen 3, with 2 sessions per model and 40 steps, Opus had been ahead; screen 4 did not reproduce that. One Haiku session submitted the starter unchanged; without it, Haiku is still below every other session (p = 0.057, 3 against 4).

**P6, charge deposition.** No clear order. In screen 2, Haiku (2.0× and 2.1×) was below both other models (2.6–3.3×), but with 2 sessions per model the smallest possible p is 0.333. In screen 1 the three overlap.

## 4. Limits

- **Small samples, few tasks.** At most 4 sessions per model and task, and at most 3 tasks per screen. So the pre-specified test cannot reach significance within a screen, and the pooled test reuses the same tasks.
- **Shared noise.** Three sessions ran at once on one laptop, so timing noise may be shared between sessions. The rank test assumes it is not. For screen 4, re-timing one kernel at a time changed no session's score by more than 10% and kept the model order (§3); screens 1–3 were not re-timed.
- **Changing conditions.** Task versions, step budgets and harness copies differ between screens 1–3 and screen 4. In screen 1, the score shown to agents counted a regime slower than the starter as 1.0; the tables recompute screen 1 without that floor.
- **Recognisable regimes.** An agent could tell P7's regime, and P6's few-particles regime, from the input sizes alone, without analysing the data (`OPEN_WORK.md` item 10).
- **Weak experts.** Expert times were taken while the tasks were built, with other work running. "Fraction of the expert" cannot be used yet.
- **Checks tightened after the screens.** Two gaps in the task checks were closed afterwards. The best final kernel of every affected session still passes. The other submissions were not re-checked, and P6's old timings for its few-particles regime were taken at a fixed size.
- **CPU and C++ only.** Nothing here is a GPU result, and nothing compares languages.

## 5. Where this is going

**Emerging thesis (hypothesis).** Current agents reliably do the routine optimization work. They differ in judgment, choosing an optimization based on the data in front of them, and in code quality; the larger model did better on both. Kernels whose difficulty is structural, such as dependency chains and irregular parallelism, remain unsolved by all of them.

**The language question.** The study's main question is whether a higher-level GPU language (Triton, CUDA.jl) helps agents more or less than CUDA C++ as kernels get harder. Sections 2.3 and 2.4 suggest a sharper version of it: does a higher-level language free the agent to focus on the decisions, or does it hide the control needed for the hard structural cases?

**What is needed to turn this into results:**
1. **More tasks, then a confirmatory CPU run.**
   - The primary test is the design's: a permutation test with tasks as blocks, with Holm correction (`DESIGN.md` §5). With 3 tasks its smallest possible p is 0.25. **PI decision, 5 Dec:** no confirmatory run until about 8 or more tasks exist, which gives a smallest possible p of 0.008.
   - Use 6 sessions per model and task. This is a heuristic, not a power analysis: for the per-task rank test at α = 0.025, 5 against 5 tolerates at most one out-of-order pair (p = 0.016), while 6 against 6 tolerates three (p = 0.015).
   - Run one session at a time on a quiet machine (the default of `scripts/run_screen.sh`, `CONTRIBUTING.md`), with 60–80 steps.
   - Re-time the final kernels with `akol final-batch`, and time the experts under the same conditions.
   - First close `OPEN_WORK.md` item 6, plus 11 if a fraction of the expert is reported. Items 1 (re-timing), 7 (calibration), 18 (P5's recall gate) and 20 (noise floor) are done.
2. **More tasks** that test judgment and structure. Seven are designed but not built (`problems/README.md`).
3. **Proper recall measurement,** including Opus, to separate memory from optimization (`OPEN_WORK.md` item 12).
4. **The GPU backend,** to run the same tasks in CUDA C++, CUDA.jl and Triton (`DESIGN.md`).
