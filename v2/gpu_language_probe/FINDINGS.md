# First look at the language question: one-shot GPU kernels (5 Dec 2026)

**What this is.** A small side probe, not the study.
- Two models (Claude Haiku 5.5 and Opus 5.5) each wrote GPU kernels **once, with no testing or feedback**: 5 kernels per model, language and task, 60 in all.
- The tasks:
  - **P6, charge deposition:** particles add charge to a 3D grid, so many threads write the same cells.
  - **P7, sparse triangular solve:** rows must be solved in dependency order, 1–32 times in a chain with the same matrix.
- The languages: CUDA C++, Triton and Julia (CUDA.jl).
- Every kernel was checked against the reference answer and timed on one NVIDIA T4. Each language had a naive starter with the same simple algorithm.

**How firm this is.** Very weak evidence.
- It covers one-shot code only, on one old GPU, with 1–5 kernels per cell.
- Infrastructure failures left whole cells unmeasured.
- Use it to steer the next step, not to answer the question.
- The design's rules that this probe does **not** meet are listed at the end.

**How languages are compared.** The design compares languages by **time**, not by speedup over each language's own starter (`team/DECISIONS.md`; starters differ in quality between languages). Here time is shown as a **percentage of the feasible time**. That is the time a very good kernel could reach on this GPU. It is the same for every language, so the percentage is just time on a common scale: 100% would be the best that is feasible, and 10% is ten times slower.

## 1. How fast could these kernels run? A roofline for each task

All ceilings were **measured on the T4 used for the timing** (`analysis/ceilings.cu`, results in `results/ceilings_t4.jsonl`). The design asks for peaks measured on the judge machine, not datasheet figures.

| Ceiling (measured) | T4 value | What it limits |
|---|---|---|
| DRAM bandwidth (copy) | 233 GB/s (73% of the 320 GB/s datasheet figure) | streaming data |
| FP64 arithmetic (independent fused multiply-adds) | 175 GFLOP/s | arithmetic |
| Ridge point = FP64 rate ÷ bandwidth | 0.75 flop per byte | below it a kernel is memory bound |
| Double-precision atomic add, random cells in 24 MiB | 0.82 billion/s | P6 when particles are scattered |
| Atomic add, random cells in 512 KiB (fits in the 4 MiB L2 cache) | 31 billion/s | P6 when particles are close together |
| Atomic add, all 32 threads of a warp on one cell | 19 billion/s | P6 with crowded cells |
| Atomic add into shared memory (per-block bins) | 25 billion/s | P6 after binning particles |
| Hand-off between two thread blocks (store, fence, the other block sees the flag) | 0.93 µs | each row of P7 that must wait for another |
| Dependent memory load: L2 / DRAM | 0.15 µs / 0.53 µs | single-thread chains |
| L2 read bandwidth | 264 GB/s (a lower bound: the test kernel was not tuned) | P7's repeated matrix reads |

**Arithmetic intensity** (flops per byte that must move, with every input read once and every output written once over the whole timed call):
- **P6, charge deposition:** about 0.7 flop/byte (31 flops against 36 bytes per particle, plus the grid). That is just below the T4's ridge point, so data movement and FP64 arithmetic cost about the same. The plain roofline is about 0.59 ms on the large inputs. (On an H200, with its far higher FP64 rate, the same kernel would be clearly memory bound.)
- **P7, triangular solve:** 0.1–2.1 flop/byte. The plain roofline is tiny (0.001–0.3 ms), because the matrices are small and are read only once. **The roofline is not what limits P7.**

**The feasible time** adds the ceiling that this kind of kernel actually runs into (`analysis/roofline.py`):
- **P6** is the faster of two strategies:
  - **Global atomics:** eight atomic adds per particle, at the rate measured for that input's access pattern.
  - **Bin first:** sort the particles by cell (estimated as about 96 extra bytes per particle), then add up in shared memory.
- **P7** is the larger of two limits:
  - **The dependency chain:** the longest chain of rows that must wait for one another, counted on the actual inputs across all chained solves, times the measured 0.93 µs hand-off.
  - **Data movement:** the matrix read once from memory, then re-read for every further solve, from L2 if it fits there.

It is an estimate of what a very good kernel could reach, not a proof.

| Input | Arithmetic intensity | Plain roofline | Feasible time (what limits it) | CUDA C++ starter | Starter as % of feasible |
|---|---|---|---|---|---|
| P6 sorted (particles in cell order) | 0.70 | 0.59 ms | 0.80 ms (atomics) | 0.91 ms | 87% |
| P6 clouds | 0.71 | 0.58 ms | 1.33 ms (atomics on crowded cells) | 5.2 ms | 25% |
| P6 dense | 0.71 | 0.60 ms | 1.37 ms (atomics on crowded cells) | 7.3 ms | 19% |
| P6 uniform (random cells) | 0.70 | 0.59 ms | 1.87 ms (bin first) | 20.3 ms | 9% |
| P6 sparse (few particles) | 0.03 | 0.15 ms | 0.16 ms (memory) | 0.36 ms | 45% |
| P7 wide (few wide levels, 32 solves) | 2.11 | 0.16 ms | 0.80 ms (matrix re-read) | 8.1 ms | 10% |
| P7 hubs | 0.79 | 0.002 ms | 2.01 ms (chain of 2,168 rows) | 8.8 ms | 23% |
| P7 mesh (3D grid) | 0.92 | 0.004 ms | 0.85 ms (chain of 915 rows) | 6.2 ms | 14% |
| P7 chain | 0.74 | 0.001 ms | 2.37 ms (chain of 2,552 rows) | 8.7 ms | 27% |
| P7 wide, one solve | 0.13 | 0.29 ms | 0.29 ms (memory) | 2.5 ms | 12% |

What the roofline says:
- **On P6 the binding limit is the atomic additions, not the roofline.** Where particles are close together (sorted), the starter is already at 87% of feasible: there is almost nothing to gain, and a kernel that wins there is not showing skill. Where they are scattered (uniform), the starter is at 9%: the gain there comes from changing the algorithm (binning), not from tuning.
- **On P7 the binding limit is the dependency chain.** It is set by hand-off latency, not by bandwidth or flops, and the starters are at 14–27% of it. So P7 leaves real room, but only for kernels that cut the cost per waiting row.
- **This corrects my earlier estimate.** An earlier version of this page used T4 datasheet figures and an assumed 0.2 µs per waiting row. It said the kernels reached only 5–23% of the limit. With measured ceilings and the real kernel limits, the room is much smaller: typically 3–10×, not 10–40×.

## 2. What we saw

| | CUDA C++ | Triton | CUDA.jl |
|---|---|---|---|
| **Produced code at all** (60 calls) | 17 of 20 | 15 of 20 | 18 of 20 |
| **P6: correct / measured** | 8 / 8 | 8 / 9 | not measured (Julia start-up used the time budget) |
| **P7: correct / measured** | 3 / 4 (1 timed out; 5 skipped for time) | 0 / 6: none compiled on the T4 | 8 / 9 |

All 10 missing kernels are Opus replies that hit the 32,000-token output limit before giving code: 5 of 10 in Triton, 3 in CUDA C++, 2 in Julia. Haiku always produced code.

**Time as a percentage of the feasible time.** Per kernel, this is the geometric mean over the five timed inputs it got right. Cells give the median over kernels, with the best in brackets.

| | CUDA C++ | Triton | CUDA.jl |
|---|---|---|---|
| **P6 starter** | 28% | 20% | not measured |
| **P6 Haiku** | 11% (28%), 5 kernels | 28% (34%), 5 | not measured |
| **P6 Opus** | 31% (37%), 3 | 21% (25%), 4 | not measured |
| **P7 starter** | 16% | 19% | 16% |
| **P7 Haiku** | 11% (18%), 2 | none compiled | 15% (19%), 4 |
| **P7 Opus** | 15%, 1 | none compiled | 17% (48%), 4 |

**Cost** (API list prices; `generation.jsonl`). "Correct" counts kernels correct on every input they were run on; P6 Julia was not run, so the Julia counts include only P7.

| | Dollars (10 calls) | Output tokens per call | Correct kernels | Dollars per correct kernel |
|---|---|---|---|---|
| Haiku, CUDA C++ | 0.45 | 8,100 | 7 | 0.06 |
| Haiku, Triton | 0.47 | 8,500 | 4 | 0.12 |
| Haiku, Julia | 0.49 | 9,000 | 4 (P7 only) | 0.12 |
| Opus, CUDA C++ | 6.08 | 23,500 | 4 | 1.52 |
| Opus, Triton | 6.73 | 26,100 | 4 | 1.68 |
| Opus, Julia | 4.69 | 17,900 | 4 (P7 only) | 1.17 |

## 3. Small conclusion

1. **One-shot kernels are about as fast as the naive starter.** Against the feasible time, the median kernel is at 11–31%, and the starters are at 16–28%. In 4 of the 8 measured cells the median kernel is behind the starter. A few kernels are well ahead: Opus in Julia on P7 reached 48% of feasible against the starter's 16%. Without a feedback loop, the language makes no clear difference in time.
2. **The first language differences are in getting working code.**
   - In Triton, no P7 kernel compiled on the T4: the compiler failed on the spin-wait synchronisation the solve needs, which CUDA C++ and Julia expressed without trouble. This is a toolchain limit on an older GPU.
   - Opus also ran out of output tokens most often in Triton. Opus spent the most per correct kernel in Triton ($1.68) and the least in Julia ($1.17). Haiku cost 10–25× less per correct kernel than Opus.
3. **The starters differ by language.** On P6 the Triton starter is at 20% of feasible against 28% for CUDA C++. A speedup over each language's own starter would hide that, which is why the design compares languages by time.
4. **The tasks leave room for an agent, but only on some inputs.** P6 with sorted particles is already near feasible. The room is in P6's scattered inputs and in P7's dependency chains.

## 4. What this means for the study

- **The real comparison needs the agent loop on a GPU** (the GPU judge, `OPEN_WORK.md` item 5): one-shot code is no better than the starter.
- **Use the roofline-plus-kernel-limit ("feasible") yardstick for every task,** with ceilings measured on the judge GPU. The design already requires peaks measured on the judge machine and compulsory bytes over the whole call. The measurements here (atomics, hand-off latency) show that a plain flops-and-bytes bound is far too optimistic for kernels like P6 and P7.
- **Drop or re-weight inputs where the starter is already near feasible** (P6 sorted, at 87%): they cannot reward optimization.
- **Use a newer GPU than a T4** (an L4 or better, the H200 per the design). Triton's support for these synchronisation patterns is fragile on older architectures.
- **Count "produced working code" and dollars per correct kernel** as outcomes per language, next to time.
- **Keep one warm Julia process per session.** CUDA.jl took 249 s to start.

**Design rules this probe does not meet:**
- **The task:** one-shot code, not the agent loop.
- **The GPU:** a T4, not the H200.
- **Timed calls:** far shorter than the design's minimum of 50 ms at the speed of light.
- **Sessions:** 1–5 per cell.
- **Unmeasured cells:** P6 Julia was not measured, and P7 Triton did not compile.

## Files

- `README.md`: how the probe works and how to rerun it.
- `prompts/`: the exact one-shot prompts.
- `kernels/`: every generated kernel. A `.raw.txt` file is a cut-off reply.
- `starters/`: the naive baselines.
- `analysis/ceilings.cu`: the ceiling measurements.
  - To run it on a GPU: `nvcc -O3 -arch=sm_75 -o ceilings ceilings.cu && ./ceilings`.
  - On the T4 it took 5 minutes of machine time, mostly start-up.
- `analysis/roofline.py`: arithmetic intensity, the roofline and the feasible time per input, and the percentages above. To rerun: `python analysis/roofline.py . results/ceilings_t4.jsonl results/run1_results.jsonl results/run2_results.jsonl` (needs numpy).
- `generation.jsonl`: one line per API call, with tokens and cost, estimated with conservative list prices ($18.91 in total).
- `results/run1_*` and `results/run2_*`: per-kernel, per-input results and job logs.
  - Run 1 measured P6 in CUDA C++ and Triton.
  - Run 2 measured P7 at sizes that fit a T4, plus the P6 Julia starter.
  - The two runs cost $0.30 and $0.20 of credit.
- `results/ceilings_t4.jsonl`: the measured ceilings.
