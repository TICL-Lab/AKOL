# The design of AKOL v2

This file states the current design in one place: what is asked, what is measured, and how. Terms are defined in `README.md`, "Words used". How the design got here, and what was dropped on the way, is in `CHANGES.md`. The older draft `archive/experiment-design-draft-2dec.md` is kept in the archive; its harness sections still hold, but its twin-task plan does not.

## 1. Questions

**Main question.** Can large language model (LLM) coding agents optimize high-performance computing (HPC) kernels, and does the language matter? In particular, does the benefit of a higher-level language (Triton, CUDA.jl) over CUDA C++ grow or reverse as kernels get harder to optimize? This needs GPUs and is not yet tested.

**What the CPU stage tests now:**
- whether the problems are sound: correct oracles, no cheap shortcuts, not recallable from memory, not too hard;
- whether models separate on them.

**Research questions the problems serve:**
- **Q1:** 8- and 4-bit precision under an error bound;
- **Q2:** small and irregular shapes;
- **Q3:** races and rounding errors that tests miss.

## 2. One session

A session is one agent run on one task. It is the unit of measurement.

| Part | Choice | Detail in |
|---|---|---|
| Agent | mini-SWE-agent, bash tool only, one command per step | `harness/README.md`, "Agent, sandbox and API key" |
| Models | Claude Haiku 5.5, Sonnet 5.5, Opus 5.5 (Fable 5.2 for spot checks) | `harness/akolbench/models.yaml` |
| What the agent gets | `spec.md`, the starter, a shell in a sandboxed workspace | `harness/tasks/README.md` |
| Budget | 60 steps; at most 10 `run` and 5 `submit` per session; a dollar cap | `harness/README.md`, "The judge and timing protocol" |
| Judge | a separate process the agent reaches only through `./bench` | same |
| Records | every step, every judged version with its code, timings and errors | `harness/MEASUREMENTS.md` |

## 3. Problems

**The set.** Ten problems, P1–P10, at four levels (L1 easy to L4 flagship). They are chosen to be hard as kernels, not as mathematics: irregular memory access, dependency chains, contention, and precision under an error bound. See `problems/README.md` for every problem and its history.

**Hidden input regimes.** Each problem is timed on several hidden kinds of input, called regimes, for example evenly spread, clustered or already-sorted particles.
- The textbook optimization wins in some regimes and loses to the starter in others.
- The text never says which is which.

So an agent must look at its inputs and decide. This replaced the twin tasks, which only tested whether a model reads the text (`CHANGES.md` §3).

**Acceptance gates.** A problem is used only after it passes gates S1–S5 on CPU (`problems/PROBLEM_SET.md` §6):
- **S1:** the oracle rejects known wrong kernels and accepts correct variants;
- **S2:** no cheap shortcut beats the expert;
- **S3:** a single reply with no tools cannot get most of the gain;
- **S4:** the recipe loses in at least one regime;
- **S5:** the problem is not too hard.

The exact wording of each gate, and how to check it, is in `CONTRIBUTING.md`, "Adding a task", step 7. Gates S6–S8 come later, and mostly need the GPU.

**Built so far (CPU, C++):**
- P5, mixed-precision sparse matrix-vector product;
- P6, charge deposition;
- P7, sparse triangular solve.

## 4. Measurements

- **Correctness.** A submission must pass the task's oracle on every hidden case. The oracle is the judge's reference and checking code.
- **Speedup.** Starter time divided by candidate time. Both are timed in interleaved repetitions on the same fresh inputs, under a machine-wide lock (which does not yet cover other sessions' shells; `OPEN_WORK.md` item 13).
- **Regime score.** The geometric mean of the speedups across regimes. The slowest regime is reported beside it.
- **Time and speed-of-light fraction.** Every result reports the candidate's time, its speedup and its fraction of the speed of light (`EXPERIMENT_DESIGN.md` §6).
  - **The speed of light** is a lower bound on any kernel's time: max(weighted flops ÷ peak flop rate, compulsory bytes ÷ bandwidth). Compulsory bytes means every input read once and every output written once over the whole timed call (§4.3). Peaks are measured on the judge machine (`akol calibrate`).
  - **Languages are compared by time** (equivalently, by speed-of-light fraction, since the bound is shared), never by speedup over each language's own starter.
  - **On the GPU,** a "feasible" bound adds each kernel's binding limit, such as atomics or dependency latency, measured on the same GPU (`gpu_language_probe/FINDINGS.md` §1).
  - A fraction above 1 is flagged and investigated.
- **Determinism.** The judge reruns the kernel and compares the outputs bit for bit. Today only P6 (charge deposition) fails a case on a mismatch (through its own check); for the other tasks a mismatch is recorded, not enforced. Races that depend on the core count are not probed (`harness/README.md`).
- **Recall.** One call per model and task with no tools and no testing, scored by the same judge. It measures how much of the result comes from memory.
- **Cost and effort.** Tokens, dollars, steps and time to the first correct version.

## 5. Analysis plan for a confirmatory run

- **Primary tests** (`EXPERIMENT_DESIGN.md` §1 and §10):
  - **One value per block first.** Sessions on one task share its difficulty, so tasks, not sessions, are the sample. For model contrasts, use a within-block permutation test with tasks as blocks, on the mean log score per model and task. For language contrasts, use the same test on mean log time, with tasks as blocks.
  - **Multiple comparisons:** Holm correction across the confirmatory tests.
  - **Everything else is exploratory.** Report all other comparisons as exploratory.
- **Sample size in tasks (PI decision, 5 Dec):** no confirmatory run until there are about 8 or more tasks, so that the block test can reach significance (the smallest possible p with 8 blocks is 0.008).
- **Secondary, per task:** an exact two-sided rank (Mann–Whitney) test on regime scores, Holm-corrected across tasks. A session with no correct submission ranks lowest. With few tasks it is the more informative test, but it treats sessions as independent.
- **Reported with every comparison:** the median with a 95% bootstrap confidence interval, fast_p (the share of sessions that are correct and faster than p× the starter), and cost (dollars, tokens, dollars per correct session, time to first correct version).
- **Sessions.** 6 per model and task, one session at a time, on a quiet machine. Then re-time every final kernel with `akol final-batch`.
- **Why these numbers.** See `RESULTS.md` §5.

## 6. Languages and devices

- **Now:** CPU, C++ only, on macOS. The harness's sandbox is macOS-only (`harness/README.md`, "Platform").
- **Next:** GPU tracks in CUDA C++, CUDA.jl and Triton, on Linux.
  - The target GPU is the H200 (decision of 2 Dec, `EXPERIMENT_DESIGN.md`).
  - The toolchain checks in `gpu_probes/README.md` ran on an L4. The one-shot language probe ran on a T4 (`gpu_language_probe/`). Both are side checks, not the study's device.
  - The GPU backend is not written (`OPEN_WORK.md`).

## 7. Decided and open

| Decided | Open |
|---|---|
| regimes instead of twins | the size and power of the confirmatory run beyond the heuristic in `RESULTS.md` §5 |
| the score: geometric mean over regimes, minimum reported | a reference other than the expert (experts are not upper bounds yet) |
| one scaffold (mini-SWE-agent) | Linux port and GPU backend |
| independent review (7/10) before anything is built on | the six problems that exist as cards only: P2 (sparse matrix-vector product with uniform rows), P3 (acoustic wave stencil), P4 (many small Cholesky factorizations), P8 (short-range particle forces), P9 (tile low-rank product with per-tile precision), P10 (banded integer alignment) |
