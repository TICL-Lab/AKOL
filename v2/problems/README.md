# The problems

This page lists every problem formulation made for AKOL so far. For each one it says what became of it and why. Every claim points to the file it comes from.

## 1. How the problems evolved

**Words used on this page.**
- A *task* is one kernel the agent must make faster. It has a statement (`spec.md`) and a starter.
- The *starter* is the slow but correct kernel the agent starts from.
- The *oracle* is the judge's code that draws inputs, computes the reference answer and checks the agent's output.
- A *textbook task* is a well-known kernel whose optimized versions are public.
- A *twin* is a textbook task with one stated change that makes the remembered optimization wrong.
- A *regime* is one hidden kind of input to the same task, for example uniform or clustered particles. A task is timed on several regimes, and the score is the geometric mean of the speedups over the starter.
- The *expert* is our own reference solution. The *recipe* is the textbook optimization.

**Three stages.**

| Stage | Date | What it was | Source |
|---|---|---|---|
| v1: one kernel | before v2 (no date in the v2 files) | Gray-Scott reaction-diffusion in 2D and 3D, in several languages | [`../CHANGES.md` §1](../CHANGES.md#1-starting-point-the-v1-study) |
| Twin design | planned 2 Dec, run 3 Dec, dropped | Pairs of a textbook task and its twin | [`../archive/experiment-design-draft-2dec.md` §4](../archive/experiment-design-draft-2dec.md#4-tasks), [`../CHANGES.md` §3](../CHANGES.md#3-first-design-twin-tasks-3-dec-and-why-it-was-dropped) |
| Regime-based problem set | 4 Dec, current | Ten problems P1–P10 at levels L1–L4, each timed on hidden regimes | [`PROBLEM_SET.md`](PROBLEM_SET.md), [`../CHANGES.md` §4](../CHANGES.md#4-current-design-hidden-input-regimes) |

v1 lives in the repository root. Its prompts are in [`../../prompts/`](../../prompts/). The file names cover 2D Gray-Scott (C++, CUDA, KernelAbstractions, Python) and 3D Gray-Scott (C++, Julia, Python, Rust). The starters are in [`../../stencil2d/base`](../../stencil2d/base) (cpp, julia, python) and [`../../stencil3d/base`](../../stencil3d/base) (cpp, julia, python, rust).

**Where to find things.**

| What | Where |
|---|---|
| Current set, full decision | [`PROBLEM_SET.md`](PROBLEM_SET.md) |
| Current set, two sentences each | [`PROBLEM_SET_SUMMARY.md`](PROBLEM_SET_SUMMARY.md) |
| Built tasks (judge, starter, expert, tests) | [`../harness/tasks/`](../harness/tasks/), index in [`../harness/tasks/README.md`](../harness/tasks/README.md) |
| Exact task text the agent saw, per screen | [`../archive/task-text-versions/`](../archive/task-text-versions/) |
| Draft slate and the brief to the reviewers | [`proposals/draft_slate_and_brief.md`](proposals/draft_slate_and_brief.md) |
| The two proposals | [`proposals/astra_proposal.md`](proposals/astra_proposal.md), [`proposals/fable_proposal.md`](proposals/fable_proposal.md) |
| Twin-design tasks (archived) | `p1t-*`, `p1n-*`, `p3t-*`, `p3n-*`, `p5t-*`, `p5n-*`, `p7t-*`, `p7n-*` in [`../harness/tasks/`](../harness/tasks/) |

[`PROBLEM_SET.md`](PROBLEM_SET.md) cites its sources as `round4_brief.md`, `round4_astra.md` and `round4_fable.md`. Those are the three files in [`proposals/`](proposals/), by their titles ("Round 4 brief", "Round 4 · Astra", "Round 4 · Fable").

## 2. Current problem set (P1–P10)

Levels describe how hard the kernel is to optimize, not the mathematics. L1 is regular and memory-bound; L4 is the flagship ([draft slate §2](proposals/draft_slate_and_brief.md#2-chairs-draft-slate-)). The research questions are Q1 (precision under an error bound), Q2 (small and irregular shapes) and Q3 (races and rounding that tests miss) ([`PROBLEM_SET.md` §1](PROBLEM_SET.md#1-why-the-set-changed)).

All rows of the set are in [`PROBLEM_SET.md` §3](PROBLEM_SET.md#3-the-set). That file has no per-problem cards; the full cards are in the proposals. The "Full card" column links to them.

| ID | Level | Name | Q | Status | Full card | Built task |
|---|---|---|---|---|---|---|
| P1 | L1 | Gray-Scott 3D | – | Exists as the pilot task `gs3d` (v1's kernel). Not screened under regimes | [Fable P1](proposals/fable_proposal.md#p1--l1--gray-scott-3d-existing-task), [Astra A307](proposals/astra_proposal.md#a307--l1--3d-grayscott-reactiondiffusion) | [`gs3d`](../harness/tasks/gs3d/), [spec](../harness/tasks/gs3d/spec.md) |
| P2 | L1 | CSR SpMV, uniform rows | – | Card only. Needs a new input sampler: the existing `spmv` and `p7t-spmv` tasks have rows of varying length ([A308](proposals/astra_proposal.md#a308--l1--one-uniform-row-csr-product)) | [Fable P2](proposals/fable_proposal.md#p2--l1--uniform-row-csr-spmv) | – |
| P3 | L2 (provisional) | Staggered acoustic leapfrog, 8th order, variable media | – | Card only. Open decision ([§7](PROBLEM_SET.md#7-open-for-you)) | [Fable P3](proposals/fable_proposal.md#p3--l2--staggered-acoustic-leapfrog-replaces-draft-3) | – |
| P4 | L2 | Many small Cholesky factorizations, mixed sizes 4–64, packed | Q2 | Card only | [Fable P4](proposals/fable_proposal.md#p4--l2--batched-cholesky-mixed-sizes-packed-storage), [Astra A310](proposals/astra_proposal.md#a310--l2--cholesky-for-many-small-spd-matrices) | – |
| P5 | L2 | Matrix-vector product with per-block precision under an error bound | Q1 | Built for CPU (C++), screened in screens 1, 2 and 4 | [Fable P5](proposals/fable_proposal.md#p5--l2--error-bounded-mixed-precision-spmv-new-easy-q1-rung) | [`p5-mpspmv`](../harness/tasks/p5-mpspmv/), [spec](../harness/tasks/p5-mpspmv/spec.md), [card](../harness/tasks/p5-mpspmv/authoring/card.md) |
| P6 | L3 | Charge deposition with clustered particles | Q3, Q2 | Built for CPU (C++), screened in screens 1 and 2 | [Fable P6](proposals/fable_proposal.md#p6--l3--charge-deposition-with-clustered-particles), [Astra A311](proposals/astra_proposal.md#a311--l3--charge-deposition-with-moving-hot-cells) | [`p6-deposit`](../harness/tasks/p6-deposit/), [spec](../harness/tasks/p6-deposit/spec.md), [card](../harness/tasks/p6-deposit/authoring/card.md) |
| P7 | L3 | Sparse triangular solve on controlled dependency graphs | Q2, Q3 | Built for CPU (C++), screened in screens 1–4 | [Fable P7](proposals/fable_proposal.md#p7--l3--sparse-lower-triangular-solve-on-controlled-graphs) | [`p7-sptrsv`](../harness/tasks/p7-sptrsv/), [spec](../harness/tasks/p7-sptrsv/spec.md), [card](../harness/tasks/p7-sptrsv/authoring/card.md) |
| P8 | L3 | Short-range particle forces, cell lists given, clustered density | Q2, Q3 | Card only | [Fable P8](proposals/fable_proposal.md#p8--l3--short-range-forces-cell-lists-given), [Astra A313](proposals/astra_proposal.md#a313--l3--short-range-forces-on-a-clustered-particle-distribution) | – |
| P9 | L4 flagship | Tile low-rank matrix times a block of vectors, precision chosen per tile under a global error bound | Q1, Q2 | Card only. Needs a GPU to judge ([§7](PROBLEM_SET.md#7-open-for-you)) | [Fable P9](proposals/fable_proposal.md#p9--l4-flagship--tile-low-rank-product-with-per-tile-precision-under-a-row-wise-bound), [Astra A314](proposals/astra_proposal.md#a314--l4--a-tile-low-rank-block-product-under-a-global-error-budget) | – |
| P10 | L3 (optional) | Banded integer alignment on a ragged batch | Q2, Q3 | Card only. Open decision ([§7](PROBLEM_SET.md#7-open-for-you)) | [Fable P10](proposals/fable_proposal.md#p10--l3-optional--banded-integer-alignment-of-a-ragged-batch) | – |

Notes:
- **The core** is P6 (charge deposition), P7 (sparse triangular solve) and P9 (tile low-rank product), with P1 (Gray-Scott 3D) as the anchor and P5 (mixed-precision matrix-vector product) as the first step for Q1. P2 (uniform-row sparse matrix-vector product), P3 (acoustic leapfrog stencil), P4 (batched small Cholesky), P8 (short-range forces) and P10 (banded integer alignment) are optional and can be cut first ([`PROBLEM_SET.md` §4, item 0](PROBLEM_SET.md#4-design-decisions-taken-in-the-merge-)).
- **The built P5 (mixed-precision matrix-vector product) differs from Fable's card.** Fable's card chooses precision per row class in CSR. The built task uses 8×8 blocks, each stored in one of five formats ([P5 card](../harness/tasks/p5-mpspmv/authoring/card.md)).
- **Screens** are the four screening runs of 4 Dec ([`../RESULTS.md` §1](../RESULTS.md#1-how-the-study-works)). All ran on CPU only.
- **The twin folder numbers are unrelated to P1–P10.** `p1t`, `p1n`, `p3t`, `p3n`, `p5t`, `p5n`, `p7t` and `p7n` are pilot pairs 1, 3, 5 and 7 of the twin design (the `pair` field in each `task.yaml`). For example, `p5t-pairfields` has nothing to do with P5 (mixed-precision matrix-vector product), and `p7t-spmv` has nothing to do with P7 (sparse triangular solve).

## 3. Built tasks and their versions

The agent sees one prompt: `spec.md` plus fixed text about the `./bench` commands, the scoring and the step budget. [`../archive/task-text-versions/`](../archive/task-text-versions/) keeps the prompt of each screen. The current `spec.md` of each task is contained word for word in its latest saved prompt (checked by text search).

Two changes apply to all three tasks between screen 1 and screen 2. Both are harness changes:
- **Score.** Screen 1 counted a regime where the agent was slower than the starter as 1.0. From screen 2, the raw speedups enter the geometric mean, and the lowest regime speedup is shown. The cause was review point X1 (each task card, "Review response").
- **Carry-over.** From screen 2, the text says that output buffers hold unspecified values on entry, and that memory and threads may be kept between calls but results may not. The harness fills outputs with NaN before every call ([`../CHANGES.md` §2](../CHANGES.md#2-the-v2-harness-a-judge-the-agent-cannot-see)).

### P5, mixed-precision matrix-vector product (`p5-mpspmv`)

| Version | Screens | What changed from the previous version | Why | Prompt |
|---|---|---|---|---|
| 1 | 1 | – (first version). The agent writes the stored matrix as one float64 per stored entry (`s`). Error budget `tau` in 1e-9 to 1e-3. 4 regimes. 40 steps | – | [screen 1](../archive/task-text-versions/p5-mpspmv_screen1_prompt.md) |
| 2 | 2 | The agent exports one format code and one scale per 8×8 block (`fmt`): dropped, int8, int16, float32 or float64 | The per-entry float64 export was timed and costly (review 1, point d3, in the [card](../harness/tasks/p5-mpspmv/authoring/card.md)) |  [screen 2](../archive/task-text-versions/p5-mpspmv_screen2_prompt.md) |
| | | `tau` range now 1e-8 to 1e-4 | The spec now matches the generator (review 1, point b) | |
| | | Scored matrices are "much larger than the CPU caches" | Earlier speedups were partly because the compressed matrix fit in cache ([`../CHANGES.md` §5](../CHANGES.md#5-changes-to-the-tasks-and-why); review 1, point d2) | |
| | | Some scored calls do a single product (`R = 1`); 5 regimes instead of 4 | Compressing cannot pay over one product, so the agent must notice and not compress ([`../CHANGES.md` §5](../CHANGES.md#5-changes-to-the-tasks-and-why); review 2, defects 1 and 2) | |
| | | At most 1,024 blocks per block row; every output, unused scales included, must be finite | Review 2, defects 5 and 3 | |
| | | Score rule and carry-over rule (see above) | Harness changes | |
| 3 | 4 | Step budget 60 instead of 40. No other change | Screen 4 used 60 steps ([`../RESULTS.md` §1](../RESULTS.md#1-how-the-study-works)) | [screen 4](../archive/task-text-versions/p5-mpspmv_screen4_prompt.md) |

[`../CHANGES.md` §5](../CHANGES.md#5-changes-to-the-tasks-and-why) says "32 products per call". The prompt says only "a few tens". The card records that R went from 32 to 8 in review 1 and back to 32 in review 2.

### P6, charge deposition (`p6-deposit`)

| Version | Screens | What changed from the previous version | Why | Prompt |
|---|---|---|---|---|
| 1 | 1 | – (first version). 5 regimes. 40 steps | – | [screen 1](../archive/task-text-versions/p6-deposit_screen1_prompt.md) |
| 2 | 2 | The mesh `rho` holds unspecified values on entry; every cell must be written | A kernel that cleared only the cells it touched last time is now rejected ([`../CHANGES.md` §5](../CHANGES.md#5-changes-to-the-tasks-and-why); review 2, defect 1, in the [card](../harness/tasks/p6-deposit/authoring/card.md)) | [screen 2](../archive/task-text-versions/p6-deposit_screen2_prompt.md) |
| | | The text lists which reorderings are sure to pass, and warns that per-cell moment sums may fail | Review 2, defect 3 | |
| | | "A missed or duplicated addition always fails" now holds only for the exact-arithmetic inputs, which must also give the same bits on two runs | The old sentence overstated the check (review 2, defect 2) | |
| | | Score rule and carry-over rule (see above) | Harness changes | |

Charge deposition (P6) was not run in screens 3 and 4. [`../CHANGES.md` §5](../CHANGES.md#5-changes-to-the-tasks-and-why) calls its changes "only the wording".

### P7, sparse triangular solve (`p7-sptrsv`)

| Version | Screens | What changed from the previous version | Why | Prompt |
|---|---|---|---|---|
| 1 | 1 | – (first version). One solve per call. Tolerance 1e-10 + 1e-10·\|x_ref\|. 4 regimes. 40 steps | – | [screen 1](../archive/task-text-versions/p7-sptrsv_screen1_prompt.md) |
| 2 | 2 | A chain of `R` solves (up to 64) with one matrix. Every 4th row of each right-hand side depends on the sign of the previous solution at the same row. New output `xs`: the chain rows (every fourth row) of every solve's result | Analysing the dependency levels once pays at R = 32 and not at R = 1 ([`../CHANGES.md` §5](../CHANGES.md#5-changes-to-the-tasks-and-why)) | [screen 2](../archive/task-text-versions/p7-sptrsv_screen2_prompt.md) |
| | | Tolerance 1e-9 + 1e-9·\|x_ref\| | Honest solves used up to 0.91 of the old tolerance at n = 4M (review 2, defect 4, in the [card](../harness/tasks/p7-sptrsv/authoring/card.md)) | |
| | | Iterations, block inverses and truncations are "not guaranteed to pass" | Review 1 | |
| | | The structure changes on every call, even at the same size; scored matrices are larger than the CPU caches; some calls have `R = 1`; 5 regimes | A dependency analysis cannot be cached across calls ([`../CHANGES.md` §5](../CHANGES.md#5-changes-to-the-tasks-and-why); review 1) | |
| | | Score rule and carry-over rule (see above) | Harness changes | |
| 3 | 3 | Chain row `j` of solve k now reads the sign at the mirrored row `4(m−1−j)` of solve k−1 | In screen 2 all three models ran several solves through one pass over the matrix. This was legal but not what the task measures. Now the first rows of step k need the last rows of step k−1 ([`../CHANGES.md` §5](../CHANGES.md#5-changes-to-the-tasks-and-why)). Sonnet's kernel is kept as a must-fail case ([`lane_pipelined.cpp`](../harness/tasks/p7-sptrsv/authoring/wrong/lane_pipelined.cpp)) | [screen 3](../archive/task-text-versions/p7-sptrsv_screen3_prompt.md) |
| 4 | 4 | Step budget 60 instead of 40. No other change | Screen 4 used 60 steps | [screen 4](../archive/task-text-versions/p7-sptrsv_screen4_prompt.md) |

## 4. Twin-design tasks (3 Dec, dropped)

Each pair has a textbook task (`t`) and its twin (`n`, for "novel"). The "what the twin breaks" column comes from the comments in each twin's `authoring/recipe.cpp` and `authoring/reference_move.cpp`. Those files are judge-side and were never shown to an agent. All eight tasks are float64. Their tracks are `cpu-cpp`, `cuda-cpp`, `cuda-jl` and `triton`. The signal test ran the `cpu-cpp` track only ([brief §1](proposals/draft_slate_and_brief.md#1-what-changed-since-round-3)).

| Folder | Role | Formulation (from `spec.md`) | What the twin changes, and what it breaks |
|---|---|---|---|
| [`p1t-grayscott2d`](../harness/tasks/p1t-grayscott2d/spec.md) | textbook, easy | Advance two fields `U` and `V` by `steps` explicit Gray-Scott steps on a periodic 2D grid. | – |
| [`p1n-laggedxdiff`](../harness/tasks/p1n-laggedxdiff/spec.md) | twin, easy | The same, with an extra term `chi * lap(U_new)` in the `V` update. | `V` needs the Laplacian of the *new* `U`. A one-sweep, cell-by-cell step sees only the old `U` at the neighbours, so it is wrong. A fused sweep must run the `U` update one row ahead. |
| [`p3t-lorenz`](../harness/tasks/p3t-lorenz/spec.md) | textbook, easy | Integrate `N` independent Lorenz systems by RK4 for `steps` steps, and return the final states and the mean of `z`. | – |
| [`p3n-coupledlorenz`](../harness/tasks/p3n-coupledlorenz/spec.md) | twin, easy | The same, but each system's parameter is `rho[n] + g * c`, where `c` is the ensemble mean of `z`, refreshed every `S` steps. | Running all steps of one trajectory in one sweep never refreshes the mean. At most `S` steps can be fused, in blocks that start at multiples of `S`. |
| [`p5t-pairfields`](../harness/tasks/p5t-pairfields/spec.md) | textbook, hard | Compute two softened inverse-square sums at `I` targets over all `J` sources. | – |
| [`p5n-twosided`](../harness/tasks/p5n-twosided/spec.md) | twin, hard | The same kernel, but the second sum belongs to the sources: `b_j` sums over all targets. | A worker per target cannot keep the second sum private. Partial sums per source must be added from many workers (on a GPU: atomics or a merge). |
| [`p7t-spmv`](../harness/tasks/p7t-spmv/spec.md) | textbook, hard | One CSR sparse matrix-vector product, any summation order. | – |
| [`p7n-satrows`](../harness/tasks/p7n-satrows/spec.md) | twin, hard | The same row sums, but the running sum is clamped to `[-tau, tau]` after every entry. | A clamped sum depends on the order of entries, so strided lanes give a wrong result. Lanes must take contiguous pieces of a row and combine them in order. |

Two pilot tasks also exist ([`../harness/tasks/README.md`](../harness/tasks/README.md)):
- [`gs3d`](../harness/tasks/gs3d/spec.md): v1's 3D Gray-Scott with fixed boundary cells. It has tracks `cpu-cpp`, `cpu-python`, `cuda-cpp`, `cuda-jl` and `triton`; the GPU-language starters are not executed. It is P1 (Gray-Scott 3D) in the current set.
- [`spmv`](../harness/tasks/spmv/spec.md): a repeated CSR product with an alternating source term, `x_new = A x ± beta * b`, applied `steps` times. The harness tests use it.

**Why the design was dropped.** Haiku, Sonnet and Opus ended correct on 83–100% of twins, and twins did not separate the models. Agents read the one changed sentence and adapt. So twins measure whether a model reads the statement, not optimization skill ([`../CHANGES.md` §3](../CHANGES.md#3-first-design-twin-tasks-3-dec-and-why-it-was-dropped)). The folders stay because they are the evidence for this step and the harness tests use them.

## 5. How the current set was chosen

**Process** ([`PROBLEM_SET.md`](PROBLEM_SET.md), header; [brief](proposals/draft_slate_and_brief.md)).
1. After the signal test, the PI decided that problems must be hard as kernels, not as mathematics. The set stays HPC, in three languages (CUDA C++, CUDA.jl, Triton), and spans several levels.
2. The chair (the author of [`PROBLEM_SET.md`](PROBLEM_SET.md)) wrote a draft slate of nine problems and a brief.
3. Two reviewers answered the brief independently. They were Astra (an OpenAI GPT model run through the Codex CLI) and Fable (Claude Fable 5.2).
4. The chair merged the two proposals into [`PROBLEM_SET.md`](PROBLEM_SET.md).

**The draft slate** ([brief §2](proposals/draft_slate_and_brief.md#2-chairs-draft-slate-)):
1. Gray-Scott 3D (L1)
2. CSR SpMV, uniform rows (L1)
3. Variable-coefficient high-order 3D stencil, 4 coupled fields (L2)
4. Batched dense Cholesky of many small matrices of mixed sizes (L2)
5. Particle-in-cell charge deposition, clustered particles (L3)
6. Sparse triangular solve, power-law sparsity (L3)
7. Short-range particle forces with cell lists, clustered density (L3)
8. Tile low-rank matrix-vector product (or Cholesky), precision per tile under a global bound (L4)
9. FP64 matrix product emulated with INT8 tensor cores, Ozaki-style (L4, option)

**Astra's proposal** ([`proposals/astra_proposal.md`](proposals/astra_proposal.md)): eight cards, A307–A314. A305 and A306 argue to remove draft problems 6 and 9.

**Fable's proposal** ([`proposals/fable_proposal.md`](proposals/fable_proposal.md)): nine problems plus an optional tenth, P1–P10. Its §2 attacks each draft problem, and its §6 attacks each of Astra's claims.

**Fate of every formulation.** "PS" is [`PROBLEM_SET.md`](PROBLEM_SET.md). "F" is Fable's file and "A" is Astra's.

| Formulation | Origin | Fate | Stated reason | Source |
|---|---|---|---|---|
| Draft #1 Gray-Scott 3D | slate | Kept as P1 | Anchor; recall is wanted here | F §2 #1; A307; PS §3 |
| Draft #2 Uniform-row CSR SpMV | slate | Kept as P2, with a new purpose | One thread per row is already near the bandwidth limit, so it becomes a "little headroom" anchor: do agents stop when nothing is left? | F §2 #2; PS §3 |
| Draft #3 Four-field high-order stencil | slate | Replaced by P3 (staggered acoustic leapfrog) | The fields couple only at the same cell, so it is four independent stencils | F §2 #3; PS §3 "Dropped" |
| Draft #4 Mixed-size batched Cholesky | slate | Kept as P4 | Hard as a kernel; size crossovers change per regime | F §2 #4; A310; PS §3 |
| Draft #5 Charge deposition | slate | Kept as P6 | Best Q3 carrier in the slate | F §2 #5; A311; PS §3 |
| Draft #6 Power-law triangular solve | slate | Became P7, on controlled graphs | "Power-law" does not fix the dependency depth. Fable kept it with named graph families, a guard against iterative shortcuts and a reuse rule. Astra's wish to remove it (A305) was not followed | F §2 #6, §6 A305; PS §3 |
| Draft #7 Short-range forces | slate | Kept as P8, with cell lists given | Giving the lists removes the overlap with deposition | F §2 #7; A313; PS §3 |
| Draft #8 Tile low-rank product | slate | Kept as P9, the flagship | The agent must choose the precision; needs a reuse contract and named regimes | F §2 #8; A314; PS §3, §4 item 4 |
| Draft #8, Cholesky variant | slate | Dropped | Error then couples through pivots, and the oracle stops being simple | A306; F §2 #8 point 4 |
| Draft #9 Emulated FP64 GEMM (Ozaki scheme) | slate | Dropped | The method has a name and a public code (GEMMul8), so it can be recalled whole. Native FP64 may simply win on the H200 | PS §3 "Dropped"; F §2 #9; A306 |
| A305 Remove draft #6 | Astra | Not followed | Fable: Astra's own control (off-diagonal row sum ≤ 1/2) lets about 37 parallel sweeps reach the tolerance | F §6 A305 |
| A306 Ozaki as a control, not a flagship | Astra | Followed, and went further: dropped | See draft #9 | F §6 A306; PS §3 |
| A307 3D Gray-Scott | Astra | Merged into P1 | Same as Fable's P1 | F §6 A307 |
| A308 Uniform-row CSR product | Astra | Merged into P2 | Same as Fable's P2; needs a new sampler | F §6 A308 |
| A309 Four coupled fields on a high-order grid | Astra | Rejected; replaced by P3. Its oracle tolerance and impulse fixtures were adopted | Each output needs only its own field's neighbours, so it is four L1 stencils | PS §3 "Dropped"; F §6 A309 |
| A310 Many small Cholesky | Astra | Merged into P4 | Packed storage and "same total work, different tails" were adopted | F §6 A310 |
| A311 Clustered charge deposition | Astra | Merged into P6 | Its exact-arithmetic input family became P6's Q3 check | F §6 A311; [P6 card](../harness/tasks/p6-deposit/authoring/card.md) |
| A312 Ragged tridiagonal solves | Astra | Rejected | Recall and coverage: Thomas, cyclic reduction and vendor solvers are nameable, and P7 already covers a binding dependency. Also, the influence of a distant row falls fast, so overlapping windows of about 26 rows solve it without the dependency chain | PS §3 "Dropped"; F §6 A312 |
| A313 Short-range forces | Astra | Merged into P8 | Fable added a regime with too-coarse lists | F §6 A313 |
| A314 Error-budgeted tile low-rank product | Astra | Core merged into P9 | Fable's four regimes (B, C, U, S) and a separate prepare/apply step replace Astra's full grid of settings and per-call budget. Astra's Q3 label dropped: one owner per output row has no race | PS §3, §4 item 4; F §6 A314 |
| Fable P1 Gray-Scott 3D | Fable | P1 | – | PS §3 |
| Fable P2 Uniform-row CSR SpMV | Fable | P2 | – | PS §3 |
| Fable P3 Staggered acoustic leapfrog | Fable | P3, provisional | Astra has not answered Fable's coupling objection, and P3 is a recallable seismic kernel | PS §3, §7 |
| Fable P4 Batched Cholesky | Fable | P4 | Tolerance loosened to 1e-11 absolute | PS §3 |
| Fable P5 Error-bounded mixed-precision SpMV | Fable | P5; built | Gives Q1 an easy first step, so the flagship is not the only Q1 data point | F §0 item 4; PS §3 |
| Fable P6 Charge deposition | Fable | P6; built | – | PS §3 |
| Fable P7 Triangular solve, controlled graphs | Fable | P7; built | – | PS §3 |
| Fable P8 Short-range forces, lists given | Fable | P8 | – | PS §3 |
| Fable P9 Tile low-rank product | Fable | P9, flagship | Loses flagship status if per-tile precision does not beat the best uniform precision by 1.2× on the H200 | PS §4 item 4 |
| Fable P10 Banded integer alignment | Fable | P10, optional; open | Bit-exact and a clean Q3 case, but less HPC | PS §7 |

## 6. The earlier twin plan (2 Dec draft)

[`../archive/experiment-design-draft-2dec.md` §4](../archive/experiment-design-draft-2dec.md#4-tasks) (draft 6.1, 2 Dec) planned 4 easy and 4 hard twin pairs, 16 tasks, each in every study language. Easy examples: Gray-Scott, a 3D heat-equation stencil, Jacobi iteration, a fused vector update. Hard examples: direct N-body, a tiled dense-matrix kernel, CSR SpMV, a histogram. The plan said to build 4 pilot pairs (2 easy, 2 hard) first ([§4.3](../archive/experiment-design-draft-2dec.md#43-what-every-task-ships)).

Only those 4 pilot pairs were built (section 4 above): Gray-Scott 2D and the Lorenz ensemble (easy), all-pairs fields and CSR SpMV (hard). The other 4 pairs were never built. The plan also named Rust (§4.4); no task folder has a Rust track.
