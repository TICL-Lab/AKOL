# First look at the language question: one-shot GPU kernels (5 Dec 2026)

**What this is.** A small side probe, not the study. Two models (Claude Haiku 5.5 and Opus 5.5) each wrote a GPU kernel **once, with no testing or feedback**. Each wrote 5 kernels per language for two tasks:
- **P6, charge deposition:** particles add charge to a 3D grid, so many threads write the same cells.
- **P7, sparse triangular solve:** rows must be solved in dependency order.

The three languages were CUDA C++, Triton and CUDA.jl (Julia). All 60 kernels were checked against the reference answer and timed on one NVIDIA T4 against a naive starter. The starter used the same simple algorithm in all three languages.

**How firm this is.** Very weak evidence.
- It covers one-shot code only, on one old GPU, with 3–5 kernels per cell.
- Infrastructure failures left whole cells unmeasured (below).
- Use it to steer the next step, not to answer the question.

## What we saw

| | CUDA C++ | Triton | CUDA.jl |
|---|---|---|---|
| **Produced code at all** (60 calls) | 17 of 20 | 15 of 20 | 18 of 20 |
| **P6 (charge deposition): correct / measured** | 8 / 8 | 8 / 9 | not measured (Julia start-up used the time budget) |
| **P7 (triangular solve): correct / measured** | 3 / 4 (1 timed out; 5 skipped for time) | 0 / 6: none compiled on the T4 | 8 / 9 |
| **Speed vs the CUDA C++ starter, median over kernels** | P6 0.80×, P7 0.92× | P6 0.76× | P7 0.92× |

Speed is per kernel: the geometric mean over test inputs of starter time ÷ kernel time, using only inputs the kernel got right. Above 1× means faster than the starter. The cell value is the median over kernels.

All 10 missing kernels are Opus replies that hit the 32,000-token output limit before giving code: 5 of 10 in Triton, 3 in CUDA C++, 2 in Julia. Haiku always produced code.

## Small conclusion

1. **One-shot GPU kernels are rarely faster than a naive kernel.** The median kernel ran at about 0.75–0.9× the speed of the simple starter, in every language. A few were much faster: Opus in Julia reached 2.96× on P7 and Opus in CUDA C++ 1.30× on P6. Without a feedback loop, the language hardly matters for speed.
2. **The first language differences are in getting working code, not in speed.**
   - In Triton, no P7 kernel compiled on the T4. The Triton compiler failed on the spin-wait synchronisation this solve needs, the same error that broke our own first starter. This is a toolchain limit on an older GPU: CUDA C++ and Julia expressed the same pattern without trouble.
   - Opus also ran out of output tokens most often in Triton.
3. **The model effect may depend on the language.**
   - On P6, Haiku's CUDA C++ kernels were mostly slower than the starter (median 0.39×), while its Triton kernels came closer (median 0.84×).
   - Opus showed the opposite: 1.10× in CUDA C++ against 0.75× in Triton.
   - With 3–5 kernels per cell, this is a hint only.

## The same comparison against the hardware limit ("speed of light")

The speeds above are ratios against a starter. That hides a problem: the starters are not equally fast in every language. The **speed of light** is a lower bound on the time of *any* kernel on this GPU, so it is the same for every language and gives them a common yardstick. Below, 100% would mean a kernel runs at the hardware limit.

**How the limit is estimated** (`analysis/speed_of_light.py`; from T4 datasheet figures, not profiled):
- **P6, charge deposition:** the time to read every particle once and write the grid once at 320 GB/s. This is about 0.43 ms on four of the inputs (about 0.11 ms on the sparse one). FP64 arithmetic would take a little less. The bound ignores the cost of many threads adding to the same cell, so it is optimistic.
- **P7, triangular solve:** the larger of two bounds:
  - the time to stream the matrix once per solve;
  - the longest chain of rows that must wait for one another, across all chained solves, at 0.2 µs per row (one memory round trip).
  
  The chain lengths come from the actual inputs. For example, on the "chain" input 2,552 rows across 8 solves must go one after another. The 0.2 µs per row is an assumption; real synchronisation costs more, so this bound is also optimistic.

**Percent of the speed of light** (per kernel: geometric mean over the five timed inputs; correct inputs only):

| | CUDA C++ | Triton | CUDA.jl |
|---|---|---|---|
| **P6 starter** | 10.8% | 7.5% | not measured |
| **P6 Haiku**, median (best) | 4.1% (10.8%) | 10.6% (22.8%) | not measured |
| **P6 Opus**, median (best) | 11.8% (14.0%) | 8.1% (9.4%) | not measured |
| **P7 starter** | 5.6% | 6.9% | 5.6% |
| **P7 Haiku**, median (best) | 4.0% (6.5%), 2 kernels | none compiled | 5.2% (6.8%) |
| **P7 Opus**, median (best) | 5.2%, 1 kernel | none compiled | 5.9% (17.1%) |

What this adds:
- **Every kernel is far from the limit.** No kernel reached a quarter of it. The gap to the hardware (roughly 5–25×) is larger than the gap between languages for the same model (at most about 2.5×, Haiku on P6), so there is plenty of room for an agent loop to show language differences.
- **The starters differ by language.** On P6 the Triton starter reaches 7.5% against 10.8% for CUDA C++, so Triton kernels start about 30% behind. A ratio against each language's own starter hides this, which is one reason to report against the speed of light.
- **The limit depends strongly on the input.** The CUDA C++ starter for P6 reaches 47% on particles sorted by cell, but 2% on uniformly scattered particles. The room for improvement is in the hard inputs, which is where the task's judgment test lies.
- **The best single kernels:**
  - Haiku in Triton on P6, at 22.8%;
  - Opus in Julia on P7, at 17.1%.
  
  With 1–5 kernels per cell, neither says anything firm about the language.

## What this means for the study

- **The real comparison needs the agent loop on a GPU** (the GPU judge, `OPEN_WORK.md` item 5). One-shot code mostly does not beat the starter, so differences will appear only with testing and iteration.
- **Use a newer GPU than a T4** (an L4 or better). Triton's support for the synchronisation patterns these tasks need is fragile on older architectures.
- **Measure "produced working code" as a first-class outcome per language,** next to speed.
- **Report speed as a percentage of the speed of light, as well as against the starter.** It is the one yardstick that does not depend on how good each language's starter is. This answers part of the concern about baselines being equal across languages.
- **Plan for Julia start-up.** CUDA.jl took about 4 minutes to start (249 s), so a GPU judge must keep one warm Julia process per session.

## Files

- `README.md`: how the probe works and how to rerun it.
- `prompts/`: the exact one-shot prompts.
- `kernels/`: every generated kernel. A `.raw.txt` file is a cut-off reply.
- `starters/`: the naive baselines.
- `analysis/speed_of_light.py`: the hardware-limit estimates and the percentages above. To rerun: `python analysis/speed_of_light.py . results/run1_results.jsonl results/run2_results.jsonl`.
- `generation.jsonl`: one line per API call, with tokens and cost (estimated with conservative list prices; $18.91 in total).
- `results/run1_*` and `results/run2_*`: per-kernel, per-input results and job logs. Run 1 measured P6 in CUDA C++ and Triton. Run 2 measured P7 at sizes that fit a T4, plus the P6 Julia starter. The two GPU runs cost $0.30 and $0.20 of credit.
