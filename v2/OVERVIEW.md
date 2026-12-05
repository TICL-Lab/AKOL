# AKOL: state of the study (4 December 2026)

*How this page relates to the rest: the design is in `DESIGN.md`, the results and what they mean in `RESULTS.md`, the reasoning behind each step in `CHANGES.md`, and every number in `results/TABLES.md`. If this page and `RESULTS.md` differ, `RESULTS.md` is right.*

## Aim

AKOL asks whether large language model (LLM) coding agents can optimize high-performance computing (HPC) kernels, and whether the language matters. The languages are CUDA C++ and two higher-level options, Julia (CUDA.jl) and Triton. The motivating question is whether the benefit of a higher-level language grows or reverses as kernels become harder to optimize. That question needs GPUs, and nothing has been run on a GPU yet; all results below are from a CPU version of the study in C++.

## Method

**Harness.** Each session gives one agent (mini-SWE-agent driving a Claude model) a task specification, a correct but slow starter kernel, and a shell. A hidden judge offers four commands:
- `check` compiles the kernel;
- `run` tests it on hidden cases with a short timing, at most 10 times;
- `submit` scores it on hidden cases, at most 5 times;
- `status` reports the session so far.

A submission is correct only if it passes an oracle on every hidden case. It is then timed against the starter in interleaved repetitions, under a machine-wide lock. The harness records:
- error sizes per case;
- every raw timing sample;
- tokens, cost and time to the first correct version;
- a determinism check, which reruns the kernel and compares outputs bit for bit (enforced only on P6; recorded elsewhere);
- the code at every step.

Two reviewers in fresh contexts (Claude Opus 5.5, the builder's model family, and "Astra", an OpenAI model run through the Codex CLI) audited it in three rounds; both gave 7/10 in the last. More than 30 defects were fixed, each with a test that fails before the fix. Of 619 tests, 618 pass and 1 is an expected failure.

**First design: twin tasks (abandoned).** Four famous kernels were each paired with a "twin": the same kernel with one stated change that makes the memorized optimization wrong. For example, a sparse matrix-vector product became one whose row sums saturate at a threshold. The signal test ran 76 sessions of 40 steps: Haiku, Sonnet and Opus on eight tasks with three sessions each, plus 4 Fable sessions that reached the judge (too few to read). Haiku, Sonnet and Opus read the changed sentence and adapted: they ended correct on 83–100% of twins, with median harness scores (speedups over the starter) of 5.4–7.2× on twins and 6.1–7.9× on textbook tasks. The twins measured whether a model reads the specification, not optimization skill, and they did not separate the models.

**Current design: hidden input regimes.** Each built problem is timed on 4 or 5 hidden input regimes (for example uniform, clustered or already sorted particles). The well-known recipe for the kernel wins in some regimes and loses to the starter in others. The regime score is the geometric mean of the speedups over the starter across regimes, with the slowest regime reported beside it. An agent that applies a memorized recipe without checking the inputs scores high in one regime and low in another. The trap is never stated in the text.

## Problem set

Ten HPC problems were specified at four difficulty levels, L1 to L4. They are chosen to be hard as kernels (irregular memory access, dependency chains, contention, precision under an error bound), not hard as mathematics. They connect to three research questions:
- assigning 8- and 4-bit precision under an error bound;
- scheduling small and irregular shapes;
- detecting races and rounding errors that tests miss.

Three problems are built as CPU versions. Each has an exact or bounded oracle, a starter, a reference "expert" solution, kernels that must be rejected (known cheats and races), and an independent review of at least 7/10.
- **P5, mixed-precision sparse matrix-vector product.** Each 8×8 block may be stored in a lower precision if a per-row error bound still holds.
- **P6, charge deposition.** Particles add charge to a grid, with clustered and sorted regimes.
- **P7, sparse triangular solve.** R chained solves with the same matrix (R = 32, 8 or 1, depending on the regime), so analysing the dependency structure once pays off for some structures and not for others.

## Results so far

Screening ran 75 sessions on Haiku, Sonnet and Opus 5.5: three early screens with 2–3 sessions per model and task, then screen 4 with 4. Three sessions ran at once on one laptop, so the timings are noisy. The full account, with every caveat, is in `RESULTS.md`; the data are in `results/TABLES.md`.
- **P5:** Opus scored above Haiku in every screen that ran P5. In screen 4, all four Opus sessions (6.7–7.7×) beat all four Haiku sessions (3.5–4.5×), p = 0.029, the smallest possible with four sessions each. Sonnet overlaps both.
- **P7:** in screen 4, Sonnet and Opus (1.8–2.2×) both scored above Haiku (0.9–1.4×). This is exploratory: an earlier, smaller screen had put Opus ahead of Sonnet, and screen 4 did not reproduce that.
- **P6:** no clear order between the models.
- With six comparisons (three pairs of models, two tasks), none of these differences survives a correction for multiple comparisons. Expert solutions are not upper bounds: agents matched or beat them on P5 and P6.

## Limitations and next steps

- **Sample size.** A confirmatory run needs 6 sessions per model and task, run one at a time on a quiet machine, with one comparison per task named in advance. Screen 4 had four per model and task, still with three sessions running at once and without correction for multiple comparisons.
- **Recall.** Haiku recovers much of its P5 result in a single call without tools (2.7–3.5× against full-session medians of 3.7–4.2×). By the study's own acceptance rule, P5 fails the recall gate; whether to harden, keep or drop it is open. Opus mostly cannot be measured in a single call: 7 of its 9 replies hit the output limit while still reasoning, before any code (6 at 16,000 tokens; at 32,000, one of two calls was cut off and the other was wrong).
- **Regime recognition.** P7's regime can be identified from sizes alone, and P6's `sparse` regime from its particle count.
- **Experts and GPUs.** Experts must be strengthened. The central cross-language question requires the GPU backend and the remaining problems, including the flagship P9, a tile low-rank product with per-tile precision.
