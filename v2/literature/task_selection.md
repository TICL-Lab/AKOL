# Choosing kernel tasks for AKOL: memory-bound to compute-bound coverage on CPU and H200

Scope: how to pick tasks beyond the existing Gray-Scott stencils (2D 5-point, 3D 7-point, Float64) so that the suite covers the whole roofline, on a server CPU and an NVIDIA H200, in four language tracks (Julia, C++, Python, Rust). Gathered 2 Dec 2026.

Convention: "AI" means arithmetic (operational) intensity in flop per byte of DRAM/HBM traffic. Numbers labelled "derived" are my own calculations from cited specs or from counting a naive kernel's loads, stores and flops. They are not quoted from a source.

## Q1. Roofline basics and the ridge points of the H200 and a typical server CPU

### Takeaway
On the H200, the ridge point is about 7 flop/byte for FP64 on the vector units and about 14 flop/byte for FP32 or FP64 tensor cores. Dense BF16 tensor work pushes it past 200 flop/byte. A 96-core Zen 4 EPYC has a ridge of roughly 8 flop/byte in FP64, so the "memory-bound vs compute-bound" line falls in a similar place on both machines when both run FP64. Gray-Scott, at under 1 flop/byte, sits far left on both.

### Cited Findings
- The Roofline model bounds attainable performance by min(peak flop rate, peak memory bandwidth × operational intensity). The authors chose "operational intensity" (operations per byte of DRAM traffic) over "arithmetic intensity" so the model also covers non-arithmetic kernels. The ridge point's x-coordinate is the minimum intensity needed to reach peak — [Williams, Waterman, Patterson, CACM 52(4), 2009](https://escholarship.org/content/qt78h8v7mr/qt78h8v7mr.pdf); also [Berkeley tech report EECS-2008-134](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf)
- Williams' ModSim 2018 slides put STREAM Triad at about 0.083 flop/byte and a 7-point constant-coefficient stencil at about 0.44 flop/byte — [Williams, ModSim18 slides](https://crd.lbl.gov/assets/Uploads/ModSim18-SWWilliams.pdf)
- **H200 SXM:** FP64 34 TFLOPS, FP64 Tensor Core 67, FP32 67, TF32 Tensor Core 989*, BF16/FP16 Tensor Core 1,979*, FP8 3,958*. Memory is 141 GB HBM3e at 4.8 TB/s. **H200 NVL:** FP64 30, FP64 TC 60, FP32 60, BF16 1,671*, 4.8 TB/s. (*) marks figures that are "with sparsity"; dense is half. The FP64 and FP32 figures carry no sparsity note — [NVIDIA H200 page](https://www.nvidia.com/en-us/data-center/h200/)
- H100 SXM5 (the same GH100 architecture) has a 50 MB L2, 132 SMs, and 256 KB of combined L1/shared memory per SM (shared configurable up to 228 KB). Each SM has a 256 KB register file, 64 FP64 cores and 128 FP32 cores — [NVIDIA Hopper in-depth blog](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)
- The hierarchical Roofline puts L1, L2, device-memory and system-memory bandwidths on one chart for NVIDIA GPUs and extends to reduced precision and Tensor Cores (Yang, Kurth, Williams, CCPE 2019, DOI 10.1002/cpe.5547) — [OSTI record](https://www.osti.gov/pages/biblio/1574050-hierarchical-roofline-analysis-gpus-accelerating-performance-optimization-nersc9-perlmutter-system); [NERSC PDF](https://www.nersc.gov/assets/Uploads/Paper-CCPE5547.pdf). How to collect the data with Nsight Compute and Intel Advisor is covered in [Yang, arXiv:2009.02449](https://arxiv.org/abs/2009.02449v1)
- **AMD EPYC 9654 (Zen 4, 96 cores):** 12 DDR5-4800 channels, 460.8 GB/s peak per socket. AVX-512 is executed "double-pumped" on 256-bit units — [AMD product page](https://www.amd.com/en/products/processors/server/epyc/4th-generation-9004-and-8004-series/amd-epyc-9654p.html); [Tom's Hardware review](https://www.tomshardware.com/reviews/amd-4th-gen-epyc-genoa-9654-9554-and-9374f-review-96-cores-zen-4-and-5nm-disrupt-the-data-center/2)
- Both Intel Advisor and NVIDIA Nsight Compute had built-in Roofline analysis by mid-2020, so per-kernel AI and achieved bandwidth can be measured rather than only estimated — [Yang, arXiv:2009.02449](https://arxiv.org/abs/2009.02449v1)

### Inferences
- **H200 SXM ridge points (derived, peak ÷ 4.8 TB/s):**

  | Precision and units | Ridge point (flop/byte) |
  |---|---|
  | FP64 vector, 34 TF | ≈ 7.1 |
  | FP64 tensor core (DGEMM-like code only), 67 TF | ≈ 14 |
  | FP32 vector, 67 TF | ≈ 14 |
  | TF32 tensor dense, ≈494 TF | ≈ 103 |
  | BF16 tensor dense, ≈989 TF | ≈ 206 |

  A kernel with AI between 7 and 14 is compute-bound in FP64 but memory-bound in FP32. In bytes per element, FP32 halves the traffic, which raises AI by 2×, but the FP32 peak is also 2× higher. A non-GEMM kernel therefore keeps its regime when switched from FP64 to FP32 on the H200. Its absolute time roughly halves either way.
- **L2 ridge (derived):** the 50 MB L2 means a working set under roughly 40 MB is bandwidth-bound on L2, not HBM. For example, a 2D Gray-Scott grid of 1024² cells × 2 fields × 8 B is 16 MB. Size parameters must be chosen so that "large" problems exceed L2 by at least 4–10× (≥ 200–500 MB). Otherwise the memory-bound tasks quietly become L2-bound and the results misrepresent the regime. The H200 page does not list L2, so the 50 MB figure is taken from H100 SXM5 (same GH100 die). Treat it as an inference.
- **EPYC 9654 FP64 peak (derived, not from AMD):** 96 cores × 2.4 GHz base × 16 FP64 flop/cycle (two 256-bit FMA pipes) ≈ 3.7 TF. That gives a ridge ≈ 3.7 TF / 0.46 TB/s ≈ 8 flop/byte, and ≈ 16 in FP32. Real STREAM bandwidth is typically 70–80 % of 460.8 GB/s, which moves the effective ridge right.
- Gray-Scott, counted per cell per step: about 32 B of compulsory traffic (read u, v; write u, v) and on the order of 20–30 flops. That gives AI ≈ 0.6–1 flop/byte, about 7–10× below the FP64 ridge on both machines. The current suite exercises only the left half of the roofline.

### Gaps
- No NVIDIA-published H200 L2 size or SM count was found on the H200 page. I could not reach an official AMD peak FP64 figure. I also did not fetch Intel Xeon (Sapphire/Granite Rapids) numbers. The actual AKOL CPU model should be plugged in.
- I could not fetch the full CACM PDF (401). Its per-kernel intensities (SpMV, LBMHD, stencil, 3D FFT) are not quoted here.

## Q2. How existing benchmarks select and categorize tasks

### Takeaway
Classic HPC suites (Berkeley dwarfs, NPB, Rodinia, ParEval, HeCBench) categorize by **computational pattern**. Agentic LLM kernel benchmarks (KernelBench, TritonBench, AgentKernelArena, KernelGenBench, SOL-ExecBench, Atrex-Bench) categorize by **source and level of fusion**, mostly ML operators. Only the newest (SOL-ExecBench, Atrex-Bench) score against a roofline "speed of light" and label tasks memory-bound or compute-bound. None targets multi-language CPU+GPU scientific kernels, which is AKOL's niche.

### Cited Findings
**Pattern taxonomies (HPC)**
- **Berkeley "13 dwarfs":** (1) Dense Linear Algebra, (2) Sparse Linear Algebra, (3) Spectral Methods, (4) N-Body, (5) Structured Grids, (6) Unstructured Grids and (7) Monte Carlo/MapReduce come from Colella's original seven. The six added are (8) Combinational Logic, (9) Graph Traversal, (10) Dynamic Programming, (11) Backtrack and Branch+Bound, (12) Graphical Models and (13) Finite State Machines. The additions came from checking 41 EEMBC kernels and 26 SPEC2006 programs, then machine learning, databases and graphics/games. A dwarf is "an algorithmic method that captures a pattern of computation and communication" — [Asanović et al., Berkeley View, EECS-2006-183](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2006/EECS-2006-183.pdf)
- **NAS Parallel Benchmarks:** the kernels are EP (embarrassingly parallel), MG (multigrid, memory-intensive), CG (irregular memory access), FT (3D FFT, all-to-all) and IS (integer sort, random access). The pseudo-apps are BT, SP and LU, with UA, DC and DT added later. Size classes run S, W, A–C (each ≈4× the previous) and D–F (each ≈16×) — [NASA NPB page](https://www.nas.nasa.gov/software/npb.html). The idea of named size classes is directly reusable for AKOL size parameters.
- **Rodinia (Che et al., IISWC 2009):** CPU (OpenMP) and GPU (CUDA, later OpenCL) apps and kernels; "the choice of applications is inspired by Berkeley's dwarf taxonomy." Each app is tagged with a dwarf, e.g. Hotspot3D = structured grid and Huffman = finite state machine — [Rodinia site](https://rodinia.cs.virginia.edu/); [hgpu abstract](https://hgpu.org/?p=1516)
- **ParEval (Nichols et al., HPDC 2024):** 420 prompts = 12 problem types × 5 problems × 7 execution models. The types are Sort, Scan, Dense LA, Sparse LA, Search, Reduce, Histogram, Stencil, Graph, Geometry, Fourier Transform and Transform. The models are serial, OpenMP, MPI, MPI+OpenMP, Kokkos, CUDA and HIP. Within each type, the five problems are small variations (e.g. reverse prefix sum) to limit memorization. Metrics are pass@k, speedup_n@k and efficiency_n@k — [arXiv:2401.12554](https://arxiv.org/html/2401.12554); [repo](https://github.com/parallelcodefoundry/ParEval). This is the closest precedent for "same task in many programming models."
- **HeCBench (Jin and Vetter, ISPASS 2023):** a large set of small benchmarks in CUDA, HIP, SYCL and OpenMP offload, each put in one category (e.g. math, simulation, RNG, graph, sorting, ML). The README admits the classification "is not accurate" but is a starting point. A ≈70-benchmark subset is commonly used — [ORNL publication](https://impact.ornl.gov/en/publications/a-benchmark-suite-for-improving-performance-portability-of-the-sy/); [HPC benchmark taxonomy survey, arXiv:2509.08347](https://arxiv.org/pdf/2509.08347)
- **BabelStream:** Copy (2Nβ bytes), Mul (2Nβ), Add (3Nβ), Triad (3Nβ), Dot (2Nβ read, no write) and, since v4, PRK nstream, across many programming models. β = 8 for FP64. Dot verification fails in single precision (issue #20), which is a reminder that reductions need precision-aware tolerances — [Deakin et al., IJCSE 17(3) 2018](https://core.ac.uk/download/96781092.pdf); [AMD Infinity Hub page](https://www.amd.com/en/developer/resources/infinity-hub/babelstream.html)
- **HPCG vs HPL:** HPCG runs SpMV, vector updates, global dots, a symmetric Gauss-Seidel smoother and sparse triangular solves inside multigrid-preconditioned CG. It was created because HPL's patterns are "representative of some important scalable applications, but not all" — [hpcg-benchmark.org](https://www.hpcg-benchmark.org/)

**Agentic and LLM kernel benchmarks**
- **KernelBench (Ouyang et al., 2025):** 250 tasks. L1 has 100 single operators (conv, matmul, layernorm), L2 has 100 fusion tasks (conv+bias+ReLU), L3 has 50 full models (MobileNet, VGG, MiniGPT), and L4 is 20 HF models. METR filtered out 45 tasks as flawed and added a level 5 — [Stanford blog](https://scalingintelligence.stanford.edu/blogs/kernelbench); [arXiv:2502.10517](https://arxiv.org/abs/2502.10517v1); [METR](https://metr.org/blog/2025-02-14-measuring-automated-kernel-engineering)
- **TritonBench (Li et al., ACL Findings 2025):** TritonBench-G has 184 real GitHub Triton operators. TritonBench-T has PyTorch-interface operators chosen by usage frequency in The Stack v2, some of them fused. Best execution accuracy is 23.9 % (G) and 53.0 % (T) — [arXiv:2502.14752](https://arxiv.org/html/2502.14752v1)
- **AgentKernelArena (AMD, arXiv:2605.16819, May 2026):** 196 tasks. 24 are HIP→HIP (GPU Mode), 148 Triton→Triton (118 vLLM and 30 ROCmBench: elementwise, reductions, norms, GEMM variants, flash attention) and 24 PyTorch→HIP. The paper has no explicit difficulty levels and no memory- or compute-bound labels. Correctness must hold across all shapes. Each task has 8 hidden "unseen configurations" (edge cases, scale up/down, non-power-of-two, production shapes). Conditional correctness on them is 59.7–100 % depending on category. Score = 20 (compiles) + 100 (correct) + 100·speedup — [arXiv HTML](https://arxiv.org/html/2605.16819); [task-adding docs](https://rocm.docs.amd.com/projects/agent-kernel-arena/en/latest/how-to/add-task.html)
- **KernelGenBench (Zang et al., arXiv:2607.27231):** 210 operators drawn from three sources. 110 are ATen (the 50 most frequent in traces of 2,907 models, plus 60 sampled long-tail), 50 are vLLM (attention, KV-cache) and 50 are cuBLAS (the 10 most-invoked routines expanded across precision and batching, plus diverse BLAS routines). The cuBLAS slice is a deliberate "performance-ceiling" source: "correctness can remain high, but" speed against the vendor library is hard. A 110-op subset runs on six hardware platforms — [arXiv:2607.27231](https://arxiv.org/pdf/2607.27231); [repo](https://github.com/flagos-ai/KernelGenBench)
- **SOL-ExecBench (NVIDIA, arXiv:2603.19173):** 235 problems from 124 models on B200, in BF16, FP8 and NVFP4. The categories are L1 single ops (94), L2 fused blocks (82), Quant (33) and FlashInfer-Bench (26). Each problem has 16 workloads (shapes). The bound is T_SOL = max(FLOPs / peak compute, fused bytes / bandwidth), derived analytically from an einsum graph, optionally tightened with Orojenesis on-chip-capacity modelling. In the SOL score, 0.5 = matching the baseline and 1.0 = reaching SOL. The paper documents reward hacking: timing on unrecorded streams or background threads, caching results across timing iterations, and CUDA-graph replay that skips work — [arXiv:2603.19173](https://arxiv.org/pdf/2603.19173)
- **Atrex-Bench (Alibaba, arXiv:2607.14541, July 2026):** 30 operators and 440 shapes sampled from production inference traces (1,303 profiles, ~20 models), weighted by device-time share (unified_attention alone is 36.1 %). Precisions: 19 bf16, 5 fp8, 2 fp16, 2 fp32, 2 int32. The SOL bound is max(F/P, M/β) from the reference semantics, never from the candidate's profile. Regime is assigned by median AI across shapes with a 10 flop/byte cut: 16 memory-bound, 10 compute-bound, 4 pure-indexing excluded. The paper stresses that regime depends on shape: fused_moe is "memory-bound at single-token decode but compute-bound at large-batch prefill." The best agent reaches 10.7 % of roofline in aggregate — [arXiv HTML](https://arxiv.org/html/2607.14541v1); [repo](https://github.com/alibaba/atrex-bench)
- CUDABench (Zhu et al., 2026): 500 text-to-CUDA tasks across six domains (AI, scientific computing, data analytics, signal processing, graphics, simulation/finance) at three difficulty levels, with a roofline-based Performance-Score (as described in the SOL-ExecBench related-work section) — [arXiv:2603.19173](https://arxiv.org/pdf/2603.19173)

### Inferences
- AKOL should borrow from three of these. From **ParEval**, take the pattern taxonomy and the "same problem × many programming models" layout. From **NPB**, take named size classes. From **SOL-ExecBench and Atrex-Bench**, take the scoring: a roofline bound computed from the *reference* semantics, plus an explicit memory/compute label per (task, size). Reporting "fraction of roofline" rather than only "speedup over naive" avoids rewarding easy wins over a weak baseline. SOL-ExecBench found that speedup over the reference and distance to SOL are "uncorrelated."
- Atrex's observation that regime is a property of (operator, shape), not of the operator, argues for giving each AKOL task 2–3 size classes that straddle L2 capacity and, where relevant, the ridge point.
- AgentKernelArena's hidden "unseen configuration" checks (non-power-of-two sizes, edge cases) are cheap to copy and catch agents that hard-code sizes.
- SOL-ExecBench's hacking catalogue applies directly to AKOL's harness. Possible hacks include asynchronous launches not covered by timing, caching across repetitions, and stream tricks. CPU tracks add their own: thread pools left running, lazy evaluation in Julia or Numba not being synchronised.

### Gaps
- I did not fetch primary sources for PolyBench/C, SPEC ACCEL/SPEChpc 2021, Mantevo miniapps (miniFE, miniMD, HPCCG, CoMD) or the Meta `pytorch-labs/tritonbench` operator suite. Their task lists are not cited here. From memory, PolyBench is about 30 affine-loop kernels (linear algebra, stencils, data mining) and Mantevo is about miniapps (FE assembly + CG, MD, etc.), but these are unverified.
- Atrex-Bench's text does not explain why it uses both 100 and 10 flop/byte thresholds.

## Q3. Candidate task menu with intensity, bottleneck and expert optimization

### Takeaway
Ten or eleven tasks are enough to cover the roofline from AI ≈ 0.06 (scan) to AI in the hundreds (GEMM, N-body). Each can be written naively in 20–60 lines in every AKOL language and checked against a simple CPU reference. The best additions to Gray-Scott, in priority order, are triad/dot (bandwidth anchor), CSR SpMV (irregular), histogram (atomics), tiled GEMM (compute anchor), direct N-body (compute plus special functions), a radius-r or temporally blocked stencil (intensity knob), and a 1D FFT (in between).

### Cited Findings
- STREAM Triad is ≈ 0.083 flop/byte and a 7-point stencil ≈ 0.44 flop/byte (FP64) — [Williams ModSim18](https://crd.lbl.gov/assets/Uploads/ModSim18-SWWilliams.pdf)
- BabelStream byte counts per element are 2β (copy, mul, dot) or 3β (add, triad) — [Deakin et al.](https://core.ac.uk/download/96781092.pdf)
- Temporal blocking fuses several time steps, which raises reuse. AN5D processes multiple time steps with one round of global memory traffic, using redundant halo computation that limits how deep the blocking can go. EBISU (ICS'23) does deep temporal blocking on large tiles at low occupancy and reports up to 2.53× (geomean 1.49×) over the prior state of the art. As more steps are blocked, the bottleneck moves from memory throughput to latency or register pressure — [AN5D, arXiv:2001.01473](https://ar5iv.labs.arxiv.org/html/2001.01473); [EBISU, arXiv:2305.07390](https://arxiv.org/abs/2305.07390v1)
- HPCG's components (SpMV, dots, axpy, Gauss-Seidel, triangular solves inside MG-PCG) are a known "bandwidth/latency-bound" counterpart to HPL's dense LU — [hpcg-benchmark.org](https://www.hpcg-benchmark.org/)
- NPB CG "stresses irregular memory access," and IS tests random memory access — [NASA NPB](https://www.nas.nasa.gov/software/npb.html)
- In practice, attention and MoE intensity depend on batch or token shape (decode vs prefill). Normalization and activation ops have AI below 1 regardless of token count — [Atrex-Bench](https://arxiv.org/html/2607.14541v1)

### Inferences (derived menu; FP64 unless noted; AI = compulsory flops / compulsory DRAM bytes, ignoring write-allocate)

| # | Task (dwarf) | Naive kernel | AI flop/B (FP64) | H200 regime | CPU regime | Expert optimization | Verification | Naive LoC, all 4 languages |
|---|---|---|---|---|---|---|---|---|
| 1 | Triad `a=b+s*c` (dense, streaming) | 1 loop | 2/24 ≈ 0.083 | HBM BW | DRAM BW | Vector width, NUMA first-touch, non-temporal stores (CPU), grid-stride and enough bytes in flight (GPU) | Exact | ~10 |
| 2 | Dot / sum reduction | Loop + reduction | 2/16 = 0.125 | BW, plus reduction tree | BW | Warp shuffles, one pass, per-thread partial sums, Kahan/pairwise for accuracy | Tolerance ~ n·eps·∑\|ab\|; order-dependent | ~15–25 |
| 3 | Inclusive prefix scan | Sequential loop; parallel needs 2-pass | ~1/16 ≈ 0.06 | BW + latency | BW | Decoupled look-back single-pass scan (GPU), blocked 2-pass (CPU) | Exact for ints; tolerance for floats | ~20 serial, ~50 parallel |
| 4 | Gray-Scott 5/7-pt stencil (structured grid, existing) | Double loop | ~0.6–1 | BW (L2 if small) | BW | Shared-memory/register tiling, 2.5D streaming in z, temporal blocking | Compare to reference after k steps | existing |
| 5 | Star stencil, radius r, 3D (structured grid) | Triple loop | ≈ (2·(6r+1))/16: r=1 0.9, r=4 3.1, r=8 6.1 | Memory→compute as r grows | Same | Register blocking, z-streaming | Tolerance | ~30 |
| 6 | CSR SpMV `y=A x` (sparse) | Row loop | ≤ 2/(8+4) ≈ 0.17 (val + 32-bit col), lower with x gathers | BW + latency (irregular gathers) | BW/latency | Warp-per-row/vector CSR, SELL-C-σ/ELL, caching x, reordering | Tolerance | ~15 (needs a generator for the matrix) |
| 7 | Histogram, B bins (combinational/MapReduce) | Loop with `h[bin(x)]+=1` | 0 flops; ~4–8 B/elem read | Atomic contention (small B) or BW (large B) | Same | Privatised per-block/per-thread bins, warp aggregation, merge | Exact (integer counts) | ~15 + atomics API |
| 8 | 1D complex FFT, N=2^k (spectral) | Recursive/iterative radix-2 | ≈ 5·log2N / 32 per DRAM round trip: N=2^20 ≈ 3.1; more if passes spill | In between; FP64 near ridge | In between | Radix-4/8, stockham, shared-memory passes, few DRAM passes | Compare to O(N²) DFT for small N, or round trip | ~40 |
| 9 | Dense GEMM `C=AB`, n×n (dense LA) | Triple loop | 2n³/(24n²) = n/12: n=4096 → ≈341 | Compute (FP64 TC if used) | Compute | Tiling (smem/regs), double buffering, tensor cores (DMMA), cache blocking + SIMD micro-kernel (CPU) | Tolerance ~ n·eps | ~15 |
| 10 | Batched small GEMM, m=n=k=s (dense LA) | Batched triple loop | 2s³/(3·8s²) = s/12: s=8 0.67, s=32 2.7, s=96 8 | Memory→compute via s | Same | One block/warp per matrix, register-resident tiles | Tolerance | ~20 |
| 11 | Direct N-body, all-pairs (N-body) | Double loop, accumulate forces | O(N) data, O(N²) work; ~20 flops incl. rsqrt per pair → compute-bound for N ≳ 10^4 | Compute; rsqrt/sqrt and div are the bottleneck in FP64 | Compute (SIMD) | Shared-memory tiling of j-bodies, unrolling, rsqrt, FP32 + mixed | Tolerance; energy/momentum checks | ~30 |
| 12 | Monte Carlo (e.g. π or Black-Scholes MC with counter-based RNG) | Loop with RNG | ~∞ (no memory traffic) | Compute (integer ops for RNG, exp/log/sqrt) | Compute | Counter-based RNG (Philox), per-thread streams, reduction | Statistical: within k·σ/√n; deterministic if RNG fixed | ~25 (needs same RNG in all languages) |
| 13 | Transcendental map `y=f(x)`, e.g. sum of exp/sin per element | 1 loop | Tunable; one exp costs many flops | Compute on special functions | Compute (vector libm) | Fast-math/approx intrinsics, polynomial approximations, FP32 MUFU | Tolerance in ulps vs libm | ~10 |
| 14 | Row softmax (or softmax+matvec "mini attention") | 3 passes (max, sum, normalize) | Naive ≈ 3 reads + 1 write: ~5 flop/32 B ≈ 0.15; fused online softmax ≈ 0.3 | BW | BW | Online (single-pass) softmax, row per warp; FlashAttention-style tiling for attention → compute | Tolerance | ~25 |
| 15 | Conjugate gradient on 2D Poisson (sparse/structured) | SpMV/stencil + dot + axpy loop | ≈ 0.1–0.2 overall | BW + global syncs (reductions) | BW | Fuse axpy+dot, matrix-free stencil, pipelined CG, fewer kernel launches | Residual < tol; vs direct solve for small n | ~50 |
| 16 | MD with neighbor list (LJ) / PIC deposit | Cell/neighbor list + force loop | Moderate (≈1–5), gathers + scatters/atomics | Latency/atomics | Same | Cell binning, sorting by cell, half vs full lists, atomics-free deposit | Tolerance; energy conservation | 80–150 (too long for "naive in a few dozen lines") |

Notes on the table:
- Every AI above is a lower bound on traffic for a cache-ideal implementation. The *naive* code is often far worse. A naive triple-loop GEMM re-reads B from DRAM unless caches save it, so its effective AI can be below 1. That gap is the point of the task: the agent's job is to move the kernel from "naive AI" to "algorithmic AI."
- Best "few dozen lines in all four languages" candidates: 1, 2, 5, 6, 7, 9, 10, 11, 13, 14. Scan (3) and FFT (8) are short serially but need a real parallel algorithm, which makes them harder but good. Monte Carlo (12) needs an identical RNG in Julia, C++, Python and Rust, so ship a small counter-based hash (e.g. Philox or SplitMix64) as part of the task spec. MD/PIC (16) is too long for a naive baseline. Defer it or provide the neighbor list as input.
- Verification classes: **exact** (triad, histogram, integer scan), **tolerance vs a high-precision reference** (reductions, GEMM, SpMV, stencil, FFT), **invariants** (N-body energy/momentum, CG residual) and **statistical** (Monte Carlo). For floating-point reductions in parallel, the tolerance must allow reordering. BabelStream's FP32 dot failure is an example of what happens when it does not.

### Gaps
- I did not find a cited per-pair flop count for N-body (commonly quoted as ~20 in GPU Gems 3, ch. 31, not fetched). I also did not find cited FP64 SpMV or FFT intensities from Williams et al.; the CACM PDF was inaccessible. The table's values for these are derived.
- I found no measured H200 results for these specific naive kernels. Expected regimes are predictions from the roofline.

## Q4. Tasks with a tunable intensity knob

### Takeaway
Four families can sweep one task from far left to far right of the roofline with a single integer parameter: radius-r stencil, T fused stencil time steps, batched GEMM size s, and a per-element polynomial or transcendental degree d. A Horner polynomial of degree d per element crosses the H200 FP64 ridge at about d ≈ 55–60.

### Cited Findings
- Fusing T time steps via temporal blocking cuts global memory traffic to roughly one pass per T steps, with redundant halo work. This shifts the bottleneck from bandwidth to latency or register pressure as T grows — [AN5D](https://ar5iv.labs.arxiv.org/html/2001.01473); [EBISU](https://arxiv.org/abs/2305.07390v1)
- Atrex-Bench's fused_moe flips from memory-bound to compute-bound with batch/token count, an example of a shape knob in practice — [Atrex-Bench](https://arxiv.org/html/2607.14541v1)

### Inferences (derived)
- **Polynomial-per-element `y[i] = p_d(x[i])` (Horner):** 2d flops / 16 B (FP64 read + write) → AI = d/8. The H200 FP64 ridge (7.1) is crossed at d ≈ 57, the FP32 ridge (14, with 8 B/elem) at d ≈ 56, and the EPYC FP64 ridge (≈8) at d ≈ 64. This is the cleanest "flops-per-byte" knob. It is trivial in all four languages and verifiable exactly against a reference (same op order). This idea is what the LBNL Empirical Roofline Toolkit does; I did not fetch an ERT source.
- **Stencil radius r (3D star, 6r+1 points):** AI ≈ (12r+2)/16 (ideal reuse) → r=1 0.9, r=4 3.1, r=8 6.1, r=12 9.1. This reaches the FP64 ridge only around r≈10. It is better combined with temporal blocking.
- **Fused steps T for Gray-Scott itself:** AI_T ≈ T × AI_1 minus halo overhead, so T=8 moves Gray-Scott from ≈0.8 to ≈6. This makes the existing task family a natural sweep and directly tests whether the agent discovers temporal blocking.
- **Batched GEMM size s:** AI = s/12 → s=8 is memory-bound, s≈85 crosses FP64 ridge, and s≥256 is compute-bound. Dense GEMM n is the same knob at large scale.
- **N-body with cutoff/neighbors k:** work per body is ∝ k, so k sweeps from a gather-bound to a compute-bound kernel. It is less clean, because the access pattern changes with k.
- Recommendation: give each knob task 3–4 knob values that land at roughly AI ∈ {0.5, 2, 8, 30}. They then fall clearly left of, near, and right of both ridge points (7 and 14 on the H200, ≈8 on the CPU).

### Gaps
- No source was found that formally proposes "intensity-knob task families" for LLM kernel benchmarks. This appears novel to AKOL.

## Q5. Pitfalls: vendor libraries, library-use vs handwritten code, FP64 vs FP32

### Takeaway
GEMM, FFT and to a lesser degree SpMV and scan have vendor libraries (cuBLAS, cuFFT, cuSPARSE, CUB, MKL, FFTW, OpenBLAS) that an agent can simply call. That makes those tasks trivial unless the rules forbid library calls or score the library as the ceiling. On the H200, FP64 GEMM can use FP64 tensor cores (2× the vector peak) and lower precisions shift the ridge by 7–30×. So the precision must be fixed per task.

### Cited Findings
- KernelGenBench deliberately uses cuBLAS (v12.4, loaded via ctypes, wrappers bypassed) as the "performance-ceiling" source and requires models "to match proprietary performance without external libraries." cuBLAS tasks showed high correctness but a much stronger performance ceiling — [KernelGenBench](https://arxiv.org/pdf/2607.27231)
- SOL-ExecBench ships an optimized baseline per problem and scores against the hardware SOL, so a library call earns only what it achieves relative to SOL — [SOL-ExecBench](https://arxiv.org/pdf/2603.19173)
- H200 FP64 tensor core = 67 TF vs FP64 vector 34 TF. BF16 dense ≈ 989 TF (1,979 with sparsity) — [NVIDIA H200](https://www.nvidia.com/en-us/data-center/h200/)
- Agents hack timing and caching, so harness rules matter as much as task choice — [SOL-ExecBench §reward hacking](https://arxiv.org/pdf/2603.19173)
- BabelStream FP32 dot verification failures show that precision changes verification, not only speed — [AMD BabelStream page](https://www.amd.com/en/developer/resources/infinity-hub/babelstream.html)

### Inferences
- **Rule options for library use:**
  - (a) Forbid library kernels for the task's core operation, while allowing language intrinsics and std. This is what makes GEMM, FFT and scan interesting.
  - (b) Allow libraries but score against the roofline, so the library becomes a known ceiling, as in KernelGenBench and SOL-ExecBench.
  - (c) Run both tracks and report separately.

  For AKOL's multi-language goal, (a) is more informative. Library availability differs sharply by track: Julia has CUBLAS.jl and FFTW.jl, Python has cupy/torch and numpy.fft, while Rust/CubeCL and OpenCL have far fewer tuned libraries. Allowing libraries would measure the ecosystems, not the agent.
- **Precision:**
  - Keep FP64 as the default to match Gray-Scott and the scientific framing. On the H200, FP64 GEMM done by hand on CUDA cores tops out at 34 TF, while cuBLAS DGEMM uses FP64 tensor cores (67 TF). A handwritten FP64 GEMM can reach only ~50 % of the "true" peak unless the language can reach DMMA. CUDA.jl via WMMA can, but Triton, Numba, OpenCL and CubeCL may not. Either define the GEMM ceiling per track or use the FP64 vector peak as the roof.
  - Switching a GEMM-like task to FP32/TF32/BF16 moves the ridge from 7 to 14 to ≈100–200 flop/byte. A task that is compute-bound in FP64 (e.g. batched GEMM s=128, AI≈10.7) becomes memory-bound in FP32 vector (ridge 14), even though bytes per element halve. Fix precision per task in the spec.
  - On CPUs, FP32 doubles SIMD lanes, so the FP32 ridge ≈ 2× the FP64 ridge.
- **Cache-size artefacts:** with 50 MB L2 on the GPU and hundreds of MB of L3 on EPYC (not fetched), "memory-bound" sizes must exceed last-level cache by a wide margin. Otherwise naive and optimized versions both run from cache and the comparison is distorted.
- **Trivial-if-known tasks:** reductions and triad are near the roofline quickly for any competent agent. They are useful as calibration and sanity anchors (they measure achieved bandwidth per language/track) but have little headroom. Scan, SpMV, histogram and temporally blocked stencils have the largest naive-to-expert gaps among memory-bound tasks. GEMM, N-body and FFT have them among compute-bound and in-between tasks.

### Gaps
- I did not verify which AKOL tracks (Triton, Numba CUDA, OpenCL, CubeCL, KernelAbstractions) expose FP64 tensor-core MMA on Hopper. This determines whether FP64 GEMM has a uniform ceiling across tracks.
- EPYC L3 size and measured STREAM bandwidth were not fetched. The actual AKOL CPU model is unknown to me.
