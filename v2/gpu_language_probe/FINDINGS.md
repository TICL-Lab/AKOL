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

## What this means for the study

- **The real comparison needs the agent loop on a GPU** (the GPU judge, `OPEN_WORK.md` item 5). One-shot code mostly does not beat the starter, so differences will appear only with testing and iteration.
- **Use a newer GPU than a T4** (an L4 or better). Triton's support for the synchronisation patterns these tasks need is fragile on older architectures.
- **Measure "produced working code" as a first-class outcome per language,** next to speed.
- **Plan for Julia start-up.** CUDA.jl took about 4 minutes to start (249 s), so a GPU judge must keep one warm Julia process per session.

## Files

- `README.md`: how the probe works and how to rerun it.
- `prompts/`: the exact one-shot prompts.
- `kernels/`: every generated kernel. A `.raw.txt` file is a cut-off reply.
- `starters/`: the naive baselines.
- `generation.jsonl`: one line per API call, with tokens and cost (estimated with conservative list prices; $18.91 in total).
- `results/run1_*` and `results/run2_*`: per-kernel, per-input results and job logs. Run 1 measured P6 in CUDA C++ and Triton. Run 2 measured P7 at sizes that fit a T4, plus the P6 Julia starter. The two GPU runs cost $0.30 and $0.20 of credit.
