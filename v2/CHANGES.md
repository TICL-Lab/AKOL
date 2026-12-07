# What changed in v2, and why

This file explains everything in `v2/`, in the order it happened (late November to 4 December 2026). Each step says what was done, why, and what it showed.

- Sections 3 and 5 interpret the design steps.
- Screening results are interpreted only in `RESULTS.md`.
- Numbers come from `results/TABLES.md` (generated from the data in `results/`), unless another source is named.
- The terms used here (session, starter, regime, regime score, harness score) are defined in `README.md`, "Words used".

## 1. Starting point: the v1 study

The repository root holds the first study (v1, `src/kernel_agent_bench`). Agents optimized the Gray-Scott reaction-diffusion stencil in several languages, in 2D and 3D. The kernel is the one from the SC25 tutorial notebook. Correctness against the baseline was a hard gate, and speed was measured on fixed workloads.

Two things motivated v2:
- **One kernel, and a famous one.** A good Gray-Scott result can come from memory rather than from optimizing. Comparing languages and models needs several kernels, including ones where the well-known recipe is wrong.
- **The session protocol is part of the measurement.** v2 runs every check and every timing in a separate judge process. The agent can reach it only through fixed commands with fixed caps. So every version the agent tests is recorded in the same way, and nothing in the agent's workspace can change how a version is checked or timed.

v2 is a new package (`harness/akolbench`). It does not import v1 code. It keeps v1's 3D Gray-Scott kernel as a pilot task (`harness/tasks/gs3d`). `harness/MEASUREMENTS.md` lists every recorded quantity, with its v1 equivalent in the last column.

## 2. The v2 harness: a judge the agent cannot see

**Design.** In each session, one agent (mini-SWE-agent driving a Claude model through the Anthropic API) gets three things:
- a task description (`spec.md`);
- the starter, a correct but slow kernel;
- a shell in a sandboxed workspace.

The agent reaches the judge only through the `./bench` command:

| Command | What it does | Limit per session |
|---|---|---|
| `check` | compiles or loads the kernel only | unlimited |
| `run` | hidden correctness cases plus a short timing | 10 |
| `submit` | hidden correctness cases plus the scored timing (5 interleaved repetitions) | 5 |
| `status` | what is left | |

The judge runs in a separate process, and its files are never in the workspace.

**Why each protection exists.** Each one closes a way to look fast without being fast:
- **Interleaved timing.** The starter and the candidate are timed in interleaved repetitions, on fresh random inputs, under a machine-wide lock. This reduces drift and order effects.
- **NaN-filled outputs.** Output buffers are filled with NaN before every call, so a kernel cannot reuse an earlier call's answer. One cheat this blocks: "clear only the cells I touched last time".
- **No file links.** The judged input tree is fixed, and files are copied without following links. In the first version, the candidate could make the judge write through a link it controlled.
- **Timer waits for the work.** The timer stops only after the candidate's work has finished. In the first version, a kernel could report "done" early.
- **Hidden order.** Regime 1 (the session's reported `speedup`) is timed at a random position among the regimes, and the input file names are random, so the agent cannot tell from names which call is which.
- **Determinism check.** The judge reruns the kernel, in the same process and in a fresh one, and compares the outputs bit for bit. This exposes races and rounding that depends on run order (research question Q3, section 4). Today only P6 (charge deposition) fails a case on a mismatch; for the other tasks it is recorded. Races that depend on the core count are not probed.
- **Deadlines.** Every judge request has an absolute deadline, so a kernel that hangs cannot stall a session.

**How it was checked.** Two independent reviewers audited the harness in three rounds: Claude Opus 5.5, and "Astra", an OpenAI GPT model run through the Codex CLI.
- More than 30 defects were found and fixed. Each fix came with a test that fails before the fix.
- In the last round, both reviewers scored the harness 7/10.
- The reports are in `reviews/`, indexed in its README.
- `archive/harness-fix-history.md` lists every fix in order. `harness/README.md`, "Known open defects", lists what is still open.
- The suite has 619 tests: 618 pass and 1 is an expected failure.

**Fixes that came from running it:**
- **Output limit.** The per-reply output limit was 8,192 tokens at the start of the signal test (section 3). Two problems followed:
  - Claude Fable 5.2, a larger Anthropic model, spent the whole limit on thinking before writing a command, so its first 24 sessions produced nothing.
  - Sonnet's replies were cut off while writing a whole file.

  The limit was raised to 32,000 for all models during the signal test. Every screen ran at 32,000 (`archive/harness-fix-history.md`). Recall calls (`akol recall`) have their own limit: 16,000 tokens until screen 4, then 32,000.
- **Compaction.** When a conversation grows too long, the harness shortens it ("compaction"). The provider then rejected the kept turns, because their thinking blocks were tied to the removed turns. Two Fable sessions in the signal test ended in this error. The kept turns are now passed on as text. Two Haiku sessions in screen 4 compacted after this fix and finished normally. These are the only real compactions so far.

## 3. First design: twin tasks (3 Dec), and why it was dropped

**Idea.** Pair four famous kernels with "twins". A twin is the same kernel with one stated change that makes the memorized optimization wrong. Example: a sparse matrix-vector product whose row sums saturate at a threshold. If agents copy recipes from memory, the twins should show more wrong versions and lower scores.

**Run.** The signal test had 76 sessions (Table S.1 in `results/TABLES.md`), with 40 steps per session:
- Haiku, Sonnet and Opus: 8 tasks × 3 sessions = 24 sessions each;
- Fable: 4 sessions that reached the judge, 2 per role. Two stopped at the dollar cap, and two ended in the compaction error after making their submissions. These are too few to read as a model result.

**Result: the twins do not separate the models.**
- Haiku, Sonnet and Opus ended with a correct submission on 83–100% of twins.
- Their median harness scores were 5.4–7.2× on twins and 6.1–7.9× on textbook tasks.
- The only trace of a trap among the three: Haiku's first tested version was wrong on 2 of 12 twins, and it then fixed both.
- Sonnet's two twin sessions without a correct submission were the output-limit fault above, not a trap.
- Fable's first tested version was wrong on 1 of its 2 twins, and it ended correct on 1 of 2.

Agents read the one changed sentence and adapt. So twins measure whether a model reads the specification, not optimization skill.

**What survived:**
- the harness;
- the observation that a single reply recovers much of the result. Table R.2 compares one call with no tools against full sessions. On 4 of the 8 twin-design tasks, Haiku's single reply is within about 12% of its session median or above it (for example, 6.45× against 6.61× on `p5n-twosided`). Three of those four are twins, so being a twin did not prevent recall. The evidence is one model (Haiku) with one call per task.

The twin tasks (`p1t`/`p1n`, `p3t`/`p3n`, `p5t`/`p5n`, `p7t`/`p7n`) stay in `harness/tasks/`. They are the evidence for this step, and the harness tests use them. They are not part of the current design.

## 4. Current design: hidden input regimes

**Idea.** Instead of a stated trap, each task is timed on several hidden kinds of input, called regimes, for example evenly spread, clustered or already-sorted particles.
- The current tasks have 5 regimes each. The screen-1 versions of P5 (mixed-precision matrix-vector product) and P7 (sparse triangular solve) had 4.
- The textbook optimization wins in some regimes and loses to the starter in others.
- Nothing in the text says which is which.

An agent that applies a memorized recipe without looking at its inputs scores high in one regime and low in another. This tests a decision, not reading.

**Score.** The regime score is the geometric mean of the speedups over the starter across regimes. The slowest regime is reported beside it.

**Problems.** Ten problems at four difficulty levels, L1 to L4 (`problems/PROBLEM_SET.md`; two-sentence versions in `problems/PROBLEM_SET_SUMMARY.md`).
- They were chosen to be hard as kernels, not as mathematics: irregular memory access, dependency chains, contention, and precision under an error bound.
- They also serve three research questions of the group:
  - Q1: 8- and 4-bit precision under an error bound;
  - Q2: small and irregular shapes;
  - Q3: races and rounding errors that tests miss.

Three problems are built as CPU (C++) versions. Each has:
- an oracle (the judge's reference and checking code);
- a starter;
- an expert solution;
- kernels that must be rejected (known cheats and races, in `authoring/wrong/`);
- correct variants that must be accepted (in `authoring/pass/` or `authoring/mustpass/`);
- an independent review of at least 7/10 (`reviews/README.md`).

| Task | What it is | Regimes (name in the code: plain words) |
|---|---|---|
| P5, mixed-precision matrix-vector product (`p5-mpspmv`) | Sparse matrix-vector product. Each 8×8 block may be stored in int8, int16 or float32, or dropped, as long as a per-row error bound holds. | decay: block magnitudes fall away from the diagonal; uniform: all blocks small; loud: a few large blocks among small ones; tight: all blocks large; decay_r1: decay's matrix with a single product |
| P6, charge deposition (`p6-deposit`) | Particles add charge to the 8 surrounding cells of a 3D grid. | clouds: many small clusters of particles; uniform: evenly spread; dense: a few very dense clouds; sorted: already sorted by cell; sparse: few particles on a large grid |
| P7, sparse triangular solve (`p7-sptrsv`) | R chained solves with one sparse lower-triangular matrix; R = 32, 8 or 1 depending on the regime. | wide: few wide levels; hubs: wide sections with single-row bottlenecks between them; mesh: a 3D grid; chain: a long chain of narrow levels; wide_r1: as wide, with a single solve |

`results/TABLES.md` defines each regime and says which choice is right in it.

## 5. Changes to the tasks, and why

Every change below came from a review or a screening run. The build notes are in each task's `authoring/` folder.

**P5, mixed-precision sparse matrix-vector product (SpMV):**
- **Bigger matrix.** The matrix was made twice the size of the cache. Earlier speedups were partly because the compressed matrix fit in cache.
- **32 products per call.** Compressing the matrix has a one-off cost, which only pays over many products.
- **A one-product regime.** The scored regime decay_r1 does a single product. There, compressing cannot pay, so a good agent must notice and not compress.

**P6, charge deposition:**
- Only the wording changed.
- A "clear only the cells I touched last time" kernel is now rejected, because outputs are NaN-filled before every call.

**P7, triangular solve:**
- **Random structure per call.** A dependency analysis cannot be cached across calls.
- **R chained solves per call.** Analysing the dependency levels once pays off at R = 32 and not at R = 1.
- **A design hole, found by the agents.**
  - In screen 2, all three models pipelined several solves through one pass over the matrix. Sonnet reached 6.8× against the expert's 2.32× (expert numbers: `harness/tasks/p7-sptrsv/authoring/gaps.md`). This was legal, but it is not what the task measures.
  - The fix: each solve's input near the top of the vector now depends on the previous solve's output near the bottom. So solve k cannot start until solve k−1 has finished, and solves can no longer share one pass over the matrix. (In `spec.md`: every fourth row is a "chain row", m is the number of chain rows, and chain row j of solve k reads the sign of chain row m−1−j of solve k−1.)
  - Sonnet's pipelined kernel is kept as a must-fail case (`harness/tasks/p7-sptrsv/authoring/wrong/lane_pipelined.cpp`).
  - The expert now scores 2.69× (`authoring/gaps.md`).

**After the screens (4 Dec): two check gaps closed.**
- **The last output row of P7 (triangular solve).** The check compared the last `xs` row and `x` with the reference separately, so the two copies could differ by up to about two tolerance units. Now the last row must equal `x` on the chain rows. A must-fail kernel that moves only that row by 0.4 tolerance units (`authoring/wrong/last_xs_not_x.cpp`) passed the old check and fails the new one. The best submission of every screen-4 triangular-solve session passes the new check.
- **The size of P6's `sparse` regime (charge deposition, few particles on a large grid).** `sparse` set every size to a fixed value (160³ mesh, 32,768 particles), so a kernel could have recognised it. Its sizes are now drawn per call around those values (`sizes.workload_range`, a new optional task.yaml key). Name and scored regimes are unchanged. The best submission of every screen-2 charge-deposition session passes at drawn sizes.

## 6. Screening (4 Dec)

The three built tasks were screened four times on 4 Dec, 75 sessions in all. Between screens the tasks were fixed (section 5). The results and how firm they are, the limits, and what a confirmatory run needs are in `RESULTS.md`. The data are in `results/TABLES.md`. The open work is in `OPEN_WORK.md`.

## 7. After the screens (4–5 Dec)

No new sessions were run. The work closed gaps that the screens and reviews had exposed:

- **Two task checks tightened** (section 5, last two bullets). The best final kernel of every affected session still passes.
- **`akol termcheck` uses the task's own `check` rule.** Before, it compared with fixed tolerances, which do not match the checks of P5 (matrix-vector product) and P6 (charge deposition). It now also reports which check rejected a changed output, so a malformed change cannot count as evidence. Results on the three built tasks did not change.
- **Re-timed results can reach the tables.** `results/export_sessions.py` reads `akol final-batch` output, and only if it matches the batch's own record. The first re-timing ran on 6 Dec (section 8).
- **The final kernels of P5 (matrix-vector product) were read** (`results/p5_kernel_reading.md`). The code confirms the account of the one-product regime in `RESULTS.md` §2.3.
- **The acceptance gates were recorded** in each task's `authoring/card.md`. P5 (matrix-vector product) fails S3, the recall gate: a single call with no tools gets too much of the gain. This is now an open decision (`OPEN_WORK.md` item 18).

These changes were reviewed four times; the last review passed at 7/10 (`reviews/README.md`).

**Design decisions applied (5 Dec).** An audit compared every design decision with the branch (`OPEN_WORK.md`, Done).
- **Speed-of-light formulas.** P5 and P7 now follow `EXPERIMENT_DESIGN.md` §4.3: compulsory bytes over the whole timed call, and a division weighted 4 flops.
  - The matrix is counted once per call instead of once per product or solve. P7 adds its n×R divisions. Vectors that are new in each product or solve (z, y, xs) are counted per product or solve.
  - Speed-of-light fractions of screens 1–4 were recomputed offline from the raw records, with the peaks each session used. The old values are kept as `*_recorded` in `results/sessions.jsonl`.
  - The 28 sessions above 1 (27 flagged) drop to none.
  - Future runs need a new study ID, because agents see the speed-of-light fraction.
- **Reporting.** The tables now report time, speed-of-light fraction, cost and tokens, with 95% bootstrap intervals and fast_p. The pre-specified test (tasks as blocks, Holm correction) replaces uncorrected per-task tests as the primary analysis; the per-task tests stay as secondary.
- **Harness.** Trial order is randomised. One session at a time is the default, under a session lock. JIT time is left out of the agent's wall-time limit.
- **Published design restored.** Three points in `DESIGN.md` had drifted from the design with no recorded decision: the speed-of-light measurement, the primary test, and the H200 as the target GPU. They now follow it again.

## 8. Quiet-machine checks (5–6 Dec)

With nothing else running on the laptop, three checks the design requires were run. Results are in `RESULTS.md` §3.
- **Calibration.** The peaks were re-measured: bandwidth unchanged, flop rate 16% lower than the 3 Dec value. The tables now use the new peaks (`results/export_sessions.py --peaks`); the values the sessions saw stay as `*_recorded`. Speed-of-light fractions of regimes limited by arithmetic rise by 19%.
- **Noise floor (A/A test)** for P5, P6 and P7 (`results/aa/`). P5 and P7 are tight; single regimes of P6 vary by up to about 20%.
- **Re-timing of screen 4.** All 24 final kernels were re-timed one at a time with the harness copy the sessions used. No session's score moved by more than 10%, and the model order held.
- **Opus recall** for P5 and P6 with a streamed, larger reply (`harness/scripts/recall_streamed.py`) did not run: the API refused the key. It stays open (`OPEN_WORK.md` item 12).
