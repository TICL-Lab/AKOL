# AKOL: state of the study (5 December 2026)

*How this page relates to the rest: the design is in `DESIGN.md`, the results and what they mean in `RESULTS.md`, the reasoning behind each step in `CHANGES.md`, and every number in `results/TABLES.md`. If this page and `RESULTS.md` differ, `RESULTS.md` is right.*

## Aim

AKOL asks whether large language model (LLM) coding agents can optimize high-performance computing (HPC) kernels, and whether the language matters. The languages are CUDA C++ and two higher-level options, Julia (CUDA.jl) and Triton. The motivating question is whether the benefit of a higher-level language grows or reverses as kernels become harder to optimize. That question needs GPUs, and nothing has been run on a GPU yet. All results below are from a CPU version of the study in C++.

## Method

**Harness.** Each session gives one agent (mini-SWE-agent driving a Claude model) a task description, a correct but slow starter kernel, and a shell. A hidden judge offers four commands:
- `check` compiles the kernel;
- `run` tests it on hidden cases with a short timing, at most 10 times;
- `submit` scores it on hidden cases, at most 5 times;
- `status` reports the session so far.

A submission is correct only if it passes an oracle (the judge's reference and checking code) on every hidden case. It is then timed against the starter in interleaved repetitions, under a machine-wide lock. The harness records:
- error sizes per case;
- every raw timing sample;
- tokens, cost and time to the first correct version;
- a determinism check, which reruns the kernel and compares outputs bit for bit (enforced only on P6, charge deposition; recorded elsewhere);
- the code at every step.

Two reviewers in fresh contexts (Claude Opus 5.5, the builder's model family, and "Astra", an OpenAI model run through the Codex CLI) audited it in three rounds; both gave 7/10 in the last. More than 30 defects were fixed, each with a test that fails before the fix. Of 619 tests, 618 pass and 1 is an expected failure.

**First design: twin tasks (abandoned).** Four famous kernels were each paired with a "twin": the same kernel with one stated change that makes the memorized optimization wrong. For example, a sparse matrix-vector product became one whose row sums saturate at a threshold. The signal test ran 76 sessions of 40 steps: Haiku, Sonnet and Opus on eight tasks with three sessions each, plus 4 sessions with Claude Fable 5.2 that reached the judge (too few to read). Haiku, Sonnet and Opus read the changed sentence and adapted: they ended correct on 83–100% of twins, with median harness scores (speedups over the starter, floored at 1) of 5.4–7.2× on twins and 6.1–7.9× on textbook tasks. The twins measured whether a model reads the task description, not optimization skill, and they did not separate the models.

**Current design: hidden input regimes.** Each built problem is timed on 4 or 5 hidden kinds of input, called regimes (for example evenly spread, clustered or already-sorted particles). The well-known recipe for the kernel wins in some regimes and loses to the starter in others. The regime score is the geometric mean of the speedups over the starter across regimes, with the slowest regime reported beside it. An agent that applies a memorized recipe without checking the inputs scores high in one regime and low in another. The trap is never stated in the text.

## Problem set

Ten HPC problems, P1–P10, were specified at four difficulty levels, from L1 (easiest) to L4 (hardest). They are chosen to be hard as kernels (irregular memory access, dependency chains, contention, precision under an error bound), not hard as mathematics. They connect to three research questions:
- assigning 8- and 4-bit precision under an error bound;
- scheduling small and irregular shapes;
- detecting races and rounding errors that tests miss.

Three problems are built as CPU versions. Each has an exact or bounded oracle, a starter, a reference "expert" solution, kernels that must be rejected (known cheats and races), and an independent review of at least 7/10.
- **P5, mixed-precision sparse matrix-vector product.** Each 8×8 block may be stored in a lower precision if a per-row error bound still holds.
- **P6, charge deposition.** Particles add charge to a grid, with clustered and sorted regimes.
- **P7, sparse triangular solve.** R chained solves with the same matrix (R = 32, 8 or 1, depending on the regime), so analysing the dependency structure once pays off for some structures and not for others.

## Results so far

Screening ran 75 sessions on Haiku, Sonnet and Opus 5.5: three early screens with 2–3 sessions per model and task, then screen 4 with 4. Three sessions ran at once on one laptop, so the timings are noisy. These are working hypotheses, not confirmed results. Four patterns stand out:

1. **The routine work is largely solved.** All three models usually end with correct kernels that are faster than the starter, and they reliably apply the standard optimizations (threads, vector instructions, cache blocking). Agents matched or beat our expert solutions on P5 (matrix-vector product) and P6 (charge deposition); our experts are weak, so this says more about the experts than the models.
2. **The models differ in judgment, and in code quality.** One visible difference is whether a kernel checks that an optimization pays off for the input at hand. In one regime of P5 (matrix-vector product) the matrix is used for a single product, so compressing it cannot pay back its cost. Reading the 12 final screen-4 kernels, all 4 Opus sessions checked for this case and skipped compression, against 2 of 4 Sonnet and 1 of 4 Haiku sessions. This fits the scores on that task: in screen 4, all four Opus sessions (6.7–7.7×) beat all four Haiku sessions (3.5–4.5×), p = 0.029, the smallest possible with four sessions each; Sonnet overlaps both. That decision explains about a quarter of the Opus–Haiku gap on P5; most of the rest goes with visibly tighter vector code in the Opus kernels. Reach: one task, 12 sessions.
3. **No model handled long dependency chains well.** On P7 (triangular solve), for the 3D-grid and long-chain matrices, a careful serial solve beats the textbook parallel method, but no model reliably found this: 14 of the 24 such regime speedups in screen 4 were between 0.9× and 1.3×. Over the whole triangular-solve task, Sonnet and Opus (1.8–2.2×) both scored above Haiku (0.9–1.4×); an earlier, smaller screen had put Opus ahead of Sonnet, and screen 4 did not reproduce that. On P6 (charge deposition) there was no clear order between the models.
4. **Part of the result may come from memory.** In one call with no tools ("recall"), the smaller models already got much of their full result. Haiku's single calls on P5 (matrix-vector product) scored 2.7–3.5×, against its full-session medians of 3.7–4.2×. With Sonnet's calls included the range is 2.7–4.9×, against Sonnet's full-session medians of 5.8–7.2×. On P6 (charge deposition) and P7 (triangular solve), recall stays near the starter.

## Limitations and next steps

- **Small samples, few tasks.** At most 4 sessions per model and task, and at most 3 tasks per screen. The design's pre-specified test uses tasks as blocks, so it cannot reach significance within one screen. Pooled over all screens it puts Haiku below Opus (Holm p = 0.012), but the pooled blocks reuse the same tasks. By PI decision (5 Dec), the confirmatory run waits until about 8 or more tasks exist.
- **Noisy timings.** Three sessions shared one laptop. The last screen's final kernels were re-timed one at a time on a quiet machine: no session's score moved by more than 10%, and the model order held. The earlier screens were not re-timed.
- **Recall.** By the study's own acceptance rule, P5 (matrix-vector product) fails the recall gate (Sonnet gets about 0.7 of the expert's gain in one regime from a single call); by PI decision (5 Dec) it stays, labelled "fails S3", with recall reported beside it. Opus mostly cannot be measured in a single call: 7 of its 9 replies hit the output limit while still reasoning, before any code (6 at 16,000 tokens; at 32,000, one of two calls was cut off and the other was wrong).
- **Regime recognition.** An agent can tell the regime of P7 (triangular solve) from the input sizes alone, and the few-particles regime of P6 (charge deposition) from its particle count.
- **Experts and GPUs.** Experts must be strengthened. The central cross-language question requires the GPU backend and the remaining problems, including the flagship P9, a tile low-rank matrix product with precision chosen per tile.
