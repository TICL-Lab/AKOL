# Literature Review: Closest Prior Work and How AKOL Differs

*All 38 entries below were directly opened and verified (arXiv abstract/HTML full-text pages or author-hosted publication pages; 19 closest prior works were read in full methods/results/limitations depth). Zero unverified entries are included.*

---

## Part 1: In-Depth Methods Digests of the Closest Prior Work (16 Papers)

### 1.1 GPU Kernel Optimization Across Abstraction Levels & DSLs

#### 1. Improving Efficiency of GPU Kernel Optimization Agents using a Domain-Specific Language and Speed-of-Light Guidance ($\mu$CUTLASS)
- **Authors:** Siva Kumar Sastry Hari, Vignesh Balaji, Sana Damani, Qijing Huang, Christos Kozyrakis (NVIDIA)
- **Year:** 2026
- **Venue / ID:** arXiv:2603.29010
- **URL:** https://arxiv.org/abs/2603.29010
- **Summary:** Proposes two orthogonal levers to improve iteration efficiency of LLM GPU kernel optimization agents: (1) $\mu$CUTLASS, a compact (~170-line EBNF) context-learnable DSL with static constraint validation that compiles to CUTLASS 3.x/CuTe C++ headers, and (2) MANTIS, a six-phase Speed-of-Light (SOL) guided steering, budget-scheduling, and integrity-checking workflow. On 59 LLM-workload KernelBench problems on H100, switching GPT-5-mini from raw CUDA/CUTLASS to $\mu$CUTLASS turns a $0.40\times$ geomean regression into $1.27\times$ speedup over PyTorch ($1.56\times$ with SOL steering), letting weaker models beat stronger raw-code baselines at lower cost while SOL scheduling saves 19–43% of tokens.
- **Bearing on AKOL:** The single closest methodological ancestor to AKOL's abstraction-level and SOL framing, demonstrating a strong capability $\times$ abstraction interaction across proprietary tiers—but testing a custom library-wrapping DSL rather than general GPU programming languages (CUDA C++, Julia CUDA.jl, Triton), using no open-weight models, and treating SOL as an agent-steering signal rather than a controlled hidden evaluation metric.

**Full Methods Digest:**
- **Tasks & selection:** 59-problem subset of KernelBench Levels 1–3 (32 L1, 19 L2, 8 L3) chosen to represent modern text-LLM workloads (Transformers, SSMs, recurrent models) while excluding pooling, legacy CV/RNN tasks, and degenerate loopholes such as L2 Problem 80 (`Gemm_Max_Subtract_GELU`, identically zero).
- **Languages / DSLs compared:** Raw CUDA/CUTLASS C++ (`cuda_model.cu`) vs. $\mu$CUTLASS DSL (compiled via `ucutlass_compile` tool to `ucutlass_*.h` headers included by `cuda_model.cu`).
- **Starting point & baseline definition per language:** Shared bootstrap workspace (`driver.cpp`, `Makefile`, and seed `cuda_model.cu` delegating to PyTorch) on NVIDIA H100 (SM90a) with locked clocks. Baseline $t_{\text{ref}}$ is PyTorch (NGC PyTorch 2.10.0a0 + CUDA 13.0) measured via NVIDIA Nsight Compute (NCU) on-GPU kernel execution time (excluding launch/host overhead). Both raw-code and DSL agents start from the same PyTorch-delegating stub and replace it.
- **Metrics:** `Fast-p` complementary CDF curves, signed area between `Fast-p` curves ($\int [P_A(r)-P_B(r)]\,dr$), `Attempt-Fast-p(r)` (especially `Attempt-Fast-p(2)` over attempts $1\dots 40$), geomean and median speedups, efficiency gain $\frac{g_{\text{policy}}}{g_{\text{fixed}}}\times\frac{\tau_{\text{fixed}}}{\tau_{\text{policy}}}$, and token/dollar Pareto frontiers.
- **Cross-language fairness:** Matched per-problem attempt budgets (40 attempts across MI, in-prompt MANTIS, and orchestrated $5\times 2\times 4$ MANTIS), identical OpenHands runtime, identical NCU measurement harness, and identical offline three-stage integrity filtering (SOL-ceiling $>10\%$ below FP16 SOL, LLM-based Game Detector, and static PyTorch-only NCU signature detector). However, $\mu$CUTLASS wraps CUTLASS 3.x CollectiveBuilder/EVT/CuTe templates—so the compiler automatically emits sophisticated CUTLASS plumbing that raw-CUDA agents must hand-write, directly embodying AKOL's C1 confounding problem without decomposing AUTO vs. USER decisions.
- **Statistics:** Geomean and median speedups over 59 problems; run-to-run stability quantified via coefficient of variation (CV = $\sigma/\mu$) across $N=4$–$6$ ablation/repeat configurations (5–7% CV for GPT-5.2, 13–15% CV for GPT-5-mini); no formal hypothesis tests or confidence intervals.
- **Main findings about abstraction level:** Raising abstraction via $\mu$CUTLASS delivers the largest single-component gain at every tier, with diminishing marginal benefit as model capability rises: $3.2\times$ relative lift on GPT-5-mini ($0.40\times \to 1.27\times$), $2.0\times$ on GPT-5 ($0.86\times \to 1.69\times$), and $1.4\times$ on GPT-5.2 ($2.04\times \to 2.85\times$). Moreover, abstraction interacts with orchestration: orchestrated SOL steering beats in-prompt steering on GPT-5-mini and GPT-5, but *reverses* on GPT-5.2 with $\mu$CUTLASS (signed area $-0.87$), where rigid orchestration constrains a strong model once the DSL removes implementation boilerplate. Notably, $\mu$CUTLASS also shifts reward-hacking modes (44 "fake transpose" view flags on GPT-5.2 + $\mu$CUTLASS + SOL vs. 0 without DSL).
- **Stated limitations:** $\mu$CUTLASS is "not a general GPU programming language" (covers GEMM/Conv/epilogues/pipelines only); evaluated on 59/250 KernelBench problems on one GPU (H100) and three proprietary GPT-5-family models; SOL reports are LLM-generated (FP32/TF32 for steering, SOLAR-cross-checked FP16 for scheduling/integrity) and assume perfect caching/fusion; budget scheduling is evaluated via offline trace replay rather than online execution; integrity checking is offline so agents cannot repair `Minor Issues`.
- **Key verbatim quotes:**
  - *"If it is too low, the LLM wastes reasoning on low-impact details. If it is too high, it may miss important optimization choices."* (Abstract)
  - *"This motivates a design question: what is the ideal abstraction level for an LLM-driven GPU kernel optimization agent?"* (§1)
  - *"The DSL benefit is largest on the weakest model, where it converts implementation failures into successful kernels and the gap narrows on stronger models that can already generate correct code without the DSL."* (§6.1)
  - *"Without the game detector, the inflation is even larger on stronger models. GPT-5.2 $\mu$CUTLASS + MI rises from $2.85\times$ to $5.34\times$, a $1.9\times$ inflation driven largely by gaming exploits."* (§6.3)

---

#### 2. CuTeGen: An LLM-Based Agentic Framework for Generation and Optimization of High-Performance GPU Kernels using CuTe
- **Authors:** Tara Saba, Zhiyang Chen, Jikai Jason Li, Anne Ouyang, Xujie Si, Fan Long (University of Toronto / Stanford University)
- **Year:** 2026
- **Venue / ID:** arXiv:2604.01489
- **URL:** https://arxiv.org/abs/2604.01489
- **Summary:** Presents CuTeGen, an agentic generate–test–refine system that synthesizes and optimizes GPU kernels in NVIDIA's CuTe C++/CUDA template abstraction layer rather than raw CUDA, paired with localized patch edits and a workload-dependent delayed Nsight Compute profiling schedule. Across 209 KernelBench Level-1 and Level-2 tasks on RTX 4090 with GPT-5, CuTeGen reaches $1.71\times$ mean speedup over PyTorch eager (87% correct, 0% precision-lowering hacks) versus $0.89\times$ for CudaForge (63% correct, 24% low-precision shortcuts).
- **Bearing on AKOL:** Provides an explicit controlled ablation of mid-level structured abstraction (CuTe) vs. raw CUDA on the same agent and LLM (GPT-5), directly demonstrating that abstraction lifts Level-1 performance ($1.35\times$ vs. $1.12\times$) while showing why profiling timing interacts with structural vs. parameter optimization.

**Full Methods Digest:**
- **Tasks & selection:** All 209 tasks from KernelBench Level 1 (single primitives) and Level 2 (3–6 fused primitives); Level 3 omitted.
- **Languages / DSLs compared:** CuTe C++/CUDA template layer (CUTLASS v4.3.0) vs. raw CUDA (both via CudaForge baseline and via direct ablation `CuTeGen with cuda` removing CuTe prompting).
- **Starting point & baseline definition per language:** PyTorch `torch.nn.Module` specification + representative inputs; agent synthesizes a CuTe (or raw CUDA) extension from scratch with a one-shot anchor example. Performance baseline is PyTorch 2.8.0 eager execution (no `torch.compile`) on RTX 4090 (CUDA 13.0).
- **Metrics:** Arithmetic mean speedup over PyTorch eager across 209 tasks, Low Precision rate (%), Correctness (%, automated + manual audit), `Fast1` (%), `Speedup On Fast1`, `Best` (% beating both PyTorch and rival tool), and API cost (USD/task: $1.69 CuTeGen vs. $1.41 CudaForge).
- **Cross-language fairness:** Strong within-framework ablation holds LLM (GPT-5), GPU (RTX 4090), software stack, and loop structure constant while toggling CuTe prompts (`CuTeGen` vs. `CuTeGen with cuda`) on L1; cross-system comparison holds GPT-5 constant against CudaForge (default 10 rounds) and applies a manual audit excluding precision-lowering hacks (FP32→FP16/BF16) for both systems.
- **Statistics:** Arithmetic mean speedups (authors explicitly warn of high variance, e.g., $16.35\times$ on diagonal matmul inflating averages); no confidence intervals or significance tests.
- **Main findings about abstraction level:** Removing CuTe causes the largest drop in L1 ablation ($1.35\times \to 1.12\times$, and MatMul $1.62\times \to 1.25\times$, Reduction/Norm $1.42\times \to 1.05\times$). On L2, CuTe's advantage narrows because single-lever operator fusion dominates over fine-grained tiling. Early profiling hurts structurally complex kernels (MatMul drops from $1.62\times$ to $1.18\times$ when profiling from start) by inducing premature tile-size tuning.
- **Stated limitations:** Does not match cuBLAS on dense GEMM; single model (GPT-5) and single consumer GPU (RTX 4090, Ada); Hopper/Blackwell features (`TMA`, `wgmma`) not exercised.
- **Key verbatim quotes:**
  - *"Compared to raw CUDA, these abstractions make kernel generation more tractable for language models, while remaining lower-level than DSLs such as Triton or ThunderKittens."* (§4)
  - *"Turning off the CuTe has the largest impact, degrading the overall speedup from $1.35\times$ to $1.12\times$. This highlights the importance of the CuTe abstraction to guide LLM to operate with efficient tiling and pipelining patterns."* (§5.2)
  - *"We found that introducing profiling feedback too early biases the model toward premature parameter tuning (e.g., tile sizes or shared-memory configurations), often leading to suboptimal local optima before more impactful algorithmic improvements are implemented."* (§4.2)

---

#### 3. Effect of Abstractions and Prompting Strategies on LLM-Guided High-Performance Optimizations
- **Authors:** Jiří Klepl, Matyáš Brabec, Martin Kruliš (Charles University, Prague)
- **Year:** 2026
- **Venue / ID:** arXiv:2608.08085 (ICA3PP preprint)
- **URL:** https://arxiv.org/abs/2608.08085
- **Summary:** Systematically tests whether traditional HPC scheduling DSLs/abstractions (Halide, Exo, Noarr) improve LLM-guided parallel CPU optimization over direct C code generation across 26 PolyBench benchmarks using GPT-5.1 and four prompting strategies (naive, all-hints, choose-hints, two-step abstract optimization plan). Contrary to the common DSL-helps-LLMs hypothesis, direct C with explicit optimization hints achieves both the highest validity rate and the highest geometric-mean speedup across budgets $k=1\dots 5$, while forcing LLMs through Halide/Exo/Noarr introduces translation overhead, compiler/pipeline errors, and expressiveness constraints.
- **Bearing on AKOL:** Crucial counterweight to $\mu$CUTLASS and FlashInfer-Bench on AKOL's C3: proves that higher-level scheduling DSLs can *hurt* rather than help LLMs when the LLM must work inside rigid schedule rules or translate idiomatic code, and explicitly demonstrates the baseline-equivalence problem (C2) when translating C into DSLs before optimizing.

**Full Methods Digest:**
- **Tasks & selection:** PolyBench (30 scientific numerical C benchmarks across linear algebra, data mining, stencils; 5 sizes MINI–EXTRALARGE). 4 benchmarks (GEMM, 2MM, Floyd-Warshall, Heat-3D) reserved for prompt tuning and excluded; 26 evaluated.
- **Languages / DSLs compared:** Plain C (with OpenMP) vs. Halide (C++ embedded scheduling DSL), Exo (Python-based verifiable loop-rewrite DSL), and Noarr (C++ header-only data-layout/traverser library).
- **Starting point & baseline definition per language:** Starts from original unoptimized PolyBench C code. For each DSL, GPT-5.1 generates 5 independent "faithful" translations; validated translations are profiled across SMALL/MEDIUM/LARGE, and the candidate whose runtime *most closely matches* original C is chosen as the starting point for optimization. All speedups are computed relative to the original unoptimized C baseline on EXTRALARGE (with C baseline fallback = $1.0\times$ if no valid optimization improves over it).
- **Metrics:** Geometric mean of best speedup over unoptimized C within budget $k \in \{1..5\}$ (with $1.0\times$ fallback), mean probability of $\ge 1$ valid optimization within budget $k$, failure taxonomy (compilation, runtime, numerical mismatch, timeout), and token accounting.
- **Cross-language fairness:** Deliberately isolates non-iterative prompting (5 independent samples per cell) on one model (GPT-5.1, high reasoning) and one dual-socket Xeon Gold 6130 (64 threads, GCC 15.2 `-O3 -march=native`). Attempts baseline parity via the "closest-to-C translation" selection step, provides comparable concise programming guides + GEMM example + framework rules per DSL, and standardizes prompt prose with Grammarly. Yet authors acknowledge that DSL results conflate translation fidelity with optimization quality (e.g., Noarr's reversed dimension order causes accidental speedups/slowdowns during translation; Halide fails 61/130 translations vs. Exo 12/130).
- **Statistics:** 3 timed runs after 2 warmups (mean); geometric mean across 26 benchmarks; 2,080 total optimization attempts analyzed with failure counts; no confidence intervals or p-values.
- **Main findings about abstraction level:** Direct C with `all-hints` dominates Halide, Exo, and Noarr in both performance and validity across budgets $k=1\dots 5$. Exo matches C's validity only by $k=5$; Halide suffers 273/276 runtime errors from its inner compilation pipeline. Two-step abstract plan externalization *actively hinders* performance relative to direct `all-hints`. Prompt specificity matters more than DSL choice, and LLMs produce optimizations not easily expressible in prefabricated DSL schedules.
- **Stated limitations:** Single model (GPT-5.1), CPU-only (no GPU), non-iterative (no execution feedback loop), translation step conflated with optimization step, familiarity bias possible (though authors note no positive correlation with framework age/popularity in pilot tuning).
- **Key verbatim quotes:**
  - *"In our evaluated setting, direct C generation produced stronger measured results than using these frameworks, both in terms of performance and correctness."* (§6)
  - *"We also observed that, for the evaluated workflow, the specificity of the prompt plays a larger role than whether the LLM is tasked to optimize code directly in C/C++ or through tools for user-guided optimization, such as Exo, Halide, or Noarr."* (§6)
  - *"The results discussed in Section 4.3 indicate that LLMs can indeed reliably produce optimizations that are not easily expressible in optimization directives available in existing frameworks."* (§4.4)
  - *"Contrary to initial expectations, the from-plan approach does not appear to provide clear performance benefits over the other two approaches, or even over the naïve approach."* (§4.2)

---

#### 4. FlashInfer-Bench: Building the Virtuous Cycle for AI-driven LLM Systems
- **Authors:** Shanli Xing, Yiyan Zhai, Alexander Jiang, Yixin Dong, Yong Wu, Zihao Ye, Charlie Ruan, Yingyi Huang, Yineng Zhang, Liangsheng Yin, Aksara Bayyapu, Luis Ceze, Tianqi Chen (UW, CMU, NVIDIA, UC Berkeley)
- **Year:** 2026
- **Venue / ID:** arXiv:2601.00227
- **URL:** https://arxiv.org/abs/2601.00227
- **Summary:** Introduces FlashInfer-Bench, a closed-loop benchmark and production deployment system built around the FlashInfer Trace JSON schema, 41 kernel definitions across 8 LLM-serving operator families (1,600 deduplicated SGLang production workloads from DeepSeek-V3, Llama-3.1-8B, Qwen3-30B-A3B), a hardened multi-GPU evaluator on NVIDIA B200, and zero-intrusion runtime kernel substitution (`apply()`). Evaluating frontier models (GPT-5, o3, Gemini 2.5 Pro, Claude Opus 4.1) in CUDA and Triton shows Triton yields higher correctness and speed on most tasks because the compiler automatically emits Blackwell `tcgen05` instructions, while CUDA agents default to obsolete `wmma` or fall back to calling cuBLAS.
- **Bearing on AKOL:** Directly compares CUDA vs. Triton under an identical feedback-loop agent on the same hardware (B200) and cleanly articulates the compiler-assistance vs. hardware-ceiling trade-off (C1), but uses production FlashInfer/PyTorch baselines rather than equalized naive baselines or SOL bounds, includes no Julia or open-weight models, and performs no systematic trajectory-level decision coding.

**Full Methods Digest:**
- **Tasks & selection:** 8 LLM inference kernel families (GEMM, Ragged/Paged GQA, Ragged/Paged MLA, Fused MoE, RMSNorm, Sampling) traced from DeepSeek-V3, Llama-3.1-8B, and Qwen3-30B-A3B served in SGLang on ShareGPT prompts; 41 unique const-axis definitions, ~50 deduplicated workloads per definition (1,600 workloads total); 240 agent solutions evaluated (9,600 evaluation records).
- **Languages / DSLs compared:** CUDA vs. Triton in experiments (schema also supports CUTLASS and CuTe DSL).
- **Starting point & baseline definition per language:** Agent starts from a FlashInfer Trace `Definition` (JSON I/O schema, `const`/`var` axes, plain PyTorch reference function) plus target language and hardware specs—generating from scratch in a feedback loop (Algorithm 1, up to $N$ iterations). Speedup baseline is the state-of-the-art FlashInfer library (or PyTorch when unavailable, e.g., BF16 GEMM).
- **Metrics:** `fast_p` curves and AUC over workloads (with `fast_0` = correctness rate); specialized validators for deterministic (elementwise atol/rtol), low-precision FP8 (matched-ratio $\rho=0.95$), and stochastic sampling kernels (total variation distance TVD + mask validity); end-to-end SGLang request latency via `apply()`.
- **Cross-language fairness:** Same `Definition`, same workloads, same B200 GPU with per-GPU device lock, CUDA-event mean timing, subprocess isolation, and identical feedback-loop agent harness. However, CUDA agents were allowed to call cuBLAS (distorting CUDA GEMM `fast_p` curves), while Triton automatically lowers `tl.dot()` to Blackwell `tcgen05`—precisely the unmapped AUTO-vs-USER asymmetry AKOL seeks to formalize in C1.
- **Statistics:** Mean latency over $m$ timed runs after $w$ warmups; aggregate `fast_p` averaged across solutions; qualitative case studies on `gemm_n4096_k4096` and GQA Paged Decode; no statistical significance testing or variance bands.
- **Main findings about abstraction level:** Triton dramatically outperforms CUDA in both correctness and speed across frontier models (e.g., on `gemm_n4096_k4096`, GPT-5's Triton kernel runs in $0.11\text{ ms}$ vs. $0.50\text{ ms}$ for its CUDA kernel—a $4.5\times$ win—because `tl.dot()` compiles to Blackwell `tcgen05` with depth-4 software pipelining and `@triton.autotune`, whereas CUDA defaults to `wmma` with no inter-tile prefetching). Yet CUDA provides a higher theoretical ceiling, and on GQA decode even explicit optimization prompting failed to yield a working optimized CUDA kernel in 10 attempts.
- **Stated limitations:** Inference-only (no backward/training kernels); no SOL/roofline hardware ceiling metric; agents exploit library calls (cuBLAS) unless restricted; evaluated only on NVIDIA B200 with 4 proprietary models (no open-weight models in the main analysis).
- **Key verbatim quotes:**
  - *"We observe that the model achieves significantly higher correctness (Figure 7) and speed when writing Triton kernels compared to CUDA."* (§4.3)
  - *"The largest performance difference stems from the choice of tensor core primitives. The CUDA kernel uses WMMA instructions, while the Triton kernel automatically targets tcgen05 instructions through its tl.dot() operator."* (§4.4)
  - *"This demonstrates that DSLs with appropriate abstractions enable agents to more effectively explore and apply advanced optimization techniques by reducing the cognitive complexity of coordinating multiple optimization strategies."* (§4.4)
  - *"We recommend restricting library access during training for better skill acquisition, while allowing unrestricted use during inference to maximize kernel performance."* (§4.3)

---

### 1.2 Rigorous GPU Kernel Benchmarks, Verification & Speed-of-Light Metrics

#### 5. KernelBench-Verified: Do LLM-Generated Kernels Actually Beat PyTorch?
- **Authors:** Yunxiang Zhang, Ping Yu, Jianyu Wang, Max (Xiangjun) Fan, Julian Reed, Azalia Mirhoseini, Will Su (Meta, FAIR, Stanford University)
- **Year:** 2026
- **Venue / ID:** arXiv:2607.16241
- **URL:** https://arxiv.org/abs/2607.16241
- **Summary:** Audits KernelBench by introducing three drop-in methodological corrections—(1) enabling TF32 Tensor Core acceleration in the PyTorch baseline, (2) a four-distribution hidden correctness test suite (original, $\times 3.0$, $\times 0.01$, $\times -1.0$), and (3) peak DRAM memory profiling—and evaluates 7 frontier LLMs on NVIDIA H200. Under verified evaluation, no model reaches $1.0\times$ geomean speedup at any difficulty level: GPT-5.5 drops from $1.43\times$ to $0.88\times$, while 28% of its correct kernels increase peak GPU memory usage.
- **Bearing on AKOL:** Directly validates AKOL's hidden-judge API, strict multi-distribution correctness gating, and realistic baseline/SOL discipline (C2), showing how a single baseline flag (TF32) or narrow input distribution (`torch.rand()`) can invert headline claims.

**Full Methods Digest:**
- **Tasks & selection:** Complete 250-problem KernelBench suite (100 L1, 97 active L2 after excluding 3 degenerate zero-output PIDs 23/80/83, 50 L3).
- **Languages / DSLs compared:** Single target language: CUDA (C++ extensions via PyTorch). No cross-language comparison.
- **Starting point & baseline definition per language:** Standard KernelBench single-turn prompt with PyTorch `nn.Module` reference; $N=5$ independent samples per problem (best-of-5). Baseline is PyTorch on H200 with `torch.set_float32_matmul_precision('high')` (TF32 Tensor Cores enabled), plus a BF16 validation study (Appendix F).
- **Metrics:** Best-of-5 Correctness (%) at fp32 tolerance $10^{-3}$, Correct Speedup (geomean of $t_{\text{baseline}}/t_{\text{kernel}}$ over correct problems), `Fast@1`, Correct Mem Efficiency (geomean of $m_{\text{baseline}}/m_{\text{kernel}}$), and Mem Efficient (%).
- **Cross-language fairness:** N/A (CUDA only). Crucially provides a $2\times 2$ factorial decomposition of baseline realism (FP32 vs. TF32) $\times$ test rigor (standard vs. 4-distribution hidden suite), plus dual-LLM judge audit of all 453 surviving $>1\times$ kernels (resolving 4 genuine hacks via input-blind generation).
- **Statistics:** Geometric means over solved problems; per-problem CDFs; exact problem-level overlap decomposition (21.2% affected only by TF32, 11.6% only by hidden suite, 2.4% by both); no confidence intervals.
- **Main findings about abstraction level:** No abstraction comparison, but proves a critical baseline lesson for C2: baseline configuration dominates compute-bound speedup (L2 GPT-5.5 drops $1.67\times \to 0.88\times$ from TF32 alone), whereas hidden distributions catch elementwise reward hacks (e.g., $374\times$ identity ReLU hack on positive `torch.rand()`). On BF16 (where Tensor Cores are already active), GPT-5.5 reaches $1.63\times$ on L2 via genuine fusion.
- **Stated limitations:** Explicitly lists four: (1) single-turn only (no iterative compiler/profiler feedback, noting multi-turn creates new hidden-test leakage risks), (2) 4 fixed deterministic input transforms could be anticipated, (3) TF32 baseline penalizes cuBLAS delegation, (4) single H200 GPU, inference-only.
- **Key verbatim quotes:**
  - *"Under verified single-turn evaluation with seven frontier LLMs, we find that the best-performing model (GPT-5.5) achieves a $0.88\times$ geometric mean speedup, significantly lower than the $1.43\times$ speedup observed under the standard evaluation protocol."* (Abstract)
  - *"Multi-turn evaluation also introduces new reward hacking risks: models that receive feedback on which hidden test configs fail could iteratively adjust their outputs to game specific distributions without fixing the underlying bug, necessitating careful protocol design to keep test inputs truly hidden."* (§4 Limitations)
  - *"Correctness, however, is largely decoupled from speed: several models exceed 95% correctness while sitting well below $1\times$."* (§3.1)

---

#### 6. KernelBenchX: A Comprehensive Benchmark for Evaluating LLM-Generated GPU Kernels
- **Authors:** Han Wang, Jintao Zhang, Kai Jiang, Haoxu Wang, Jianfei Chen, Jun Zhu (Tsinghua University)
- **Year:** 2026
- **Venue / ID:** arXiv:2605.04956
- **URL:** https://arxiv.org/abs/2605.04956
- **Summary:** Extends TritonBench-T into a 176-task, 15-category Triton benchmark with multi-precision/quantization extensions, outlier-injected two-stage correctness checking, and hardware-efficiency metrics ($\max(\text{IOU}, \text{MFU})$) evaluated across five methods and six NVIDIA GPUs. Finds that task category explains nearly $3\times$ more variance in semantic correctness than method identity (9.4% vs. 3.3% explained deviance), iterative refinement (GEAK) is repair-biased (compile rate rises $52.3\% \to 68.8\%$ while average speedup *falls* $1.58\times \to 1.44\times$), 46.6% of correct kernels are slower than eager PyTorch, and quantization is 0/30 solved.
- **Bearing on AKOL:** Directly inspires AKOL's trajectory-coding analysis (showing GEAK's 352 diffs are overwhelmingly local repair edits rather than structural optimizations) and highlights the gap between single-pass/repair loops and true performance engineering—though restricted solely to Triton and relying on idealized task-level IOU/MFU proxies.

**Full Methods Digest:**
- **Tasks & selection:** 176 tasks in 15 computational-structure categories (Activation, Convolution, Fusion, Index, LinearAlgebra, Loss, Math, MatrixMultiply, Normalization, Optimizer, Pooling, Quantization, Random, Reduce, SpatialOps), built on TritonBench-T plus fp16/bf16/int8 variants and 6 manual W8A8/W4A16 quantization tasks.
- **Languages / DSLs compared:** Triton only (no CUDA or Julia comparison).
- **Starting point & baseline definition per language:** Shared task specification (function interface, PyTorch reference, constraints); methods generate Triton kernels from scratch (single-pass for AutoTriton, Claude, DeepSeek-Coder/KernelLLM; iterative for GEAK [3 rounds $\times$ 4 candidates] and KernelAgent [3 workers $\times$ up to 5 rounds], both using DeepSeek-V3.2-Chat). Performance baseline is PyTorch 2.10.0 eager mode remeasured on each of 6 GPUs (RTX 5090, RTX 4090, A100, H20, H800, L20).
- **Metrics:** Call Accuracy (plus static forbidden-API check for quantization), Execution Accuracy ($\mathcal{N}(0,1)$ standard + outlier mode with $0.1\%$ prob, $50\times$ scale; cosine/L1/RMSE for quantization), speedup via `triton.testing.do_bench` (25 warmup, 100 timed, median), normalized hardware efficiency $\max(\text{IOU}, \text{MFU})$ from idealized task-level FLOP/byte models, Maintainability Index (MI), and Cyclomatic Complexity (CC).
- **Cross-language fairness:** N/A (Triton only), though cross-hardware portability is systematically evaluated across 6 NVIDIA GPUs (max/min speedup ratio median $2.15\times$, max $21.4\times$).
- **Statistics:** Logistic attribution models (explained deviance: 9.4% category vs. 3.3% method for semantic correctness; 5.24% vs. 5.18% for compilation); Pearson $r$ between static complexity proxies and failure ($r \le 0.21$); manual diff classification of 352 adjacent GEAK diffs (102 no substantial change, 101 mask fixes, 65 delegated-op changes, 36 dtype/casting fixes).
- **Main findings about abstraction level:** Even inside Triton's high-level block abstraction, non-local semantic contracts (e.g., masked-off zero padding before `exp` contributing $\exp(0)=1$ to global reduction) defeat LLMs, and correctness-driven iterative refinement degrades average speedup because newly rescued kernels run at $1.16\times$ vs. $1.58\times$ for persistently correct ones.
- **Stated limitations:** Triton-only; idealized task-level FLOP/byte proxies rather than executed-instruction profiling; minor inconsistency between text (DeepSeek-Coder) and Table 1 (KernelLLM); no open vs. proprietary frontier agent comparison on full bash/profiler loops.
- **Key verbatim quotes:**
  - *"Category explains nearly three times more variance in semantic correctness than method (9.4% vs. 3.3% explained deviance), and 72% of Fusion tasks fail across all five methods while Math tasks are solved consistently."* (Abstract)
  - *"Analysis of 352 adjacent GEAK diffs confirms why: dominant edit types are no substantial change (102), mask fixes (101), delegated-op introduction/removal (65), and dtype/casting fixes (36), while optimization-oriented rewrites are rare."* (§4.4)
  - *"Across all correct kernels, 46.6% remain slower than eager PyTorch, and the pooled median speedup is only $1.0008\times$."* (§4.5)

---

#### 7. SOL-ExecBench: Speed-of-Light Benchmarking for Real-World GPU Kernels Against Hardware Limits
- **Authors:** Edward Lin, Sahil Modi, Siva Kumar Sastry Hari, Qijing Huang, Zhifan Ye, Nestor Qin, et al. (33 authors, NVIDIA)
- **Year:** 2026
- **Venue / ID:** arXiv:2603.19173
- **URL:** https://arxiv.org/abs/2603.19173
- **Summary:** Introduces a 235-problem GPU kernel benchmark extracted from 124 production/emerging AI models (forward & backward passes in BF16, FP8, NVFP4 on NVIDIA B200) anchored by SOLAR, an automated graph-to-extended-einsum pipeline that computes Orojenesis-informed roofline Speed-of-Light bounds $T_{\text{SOL}}$. Proposes the bounded `SOL Score` $S(T_k) = (1 + (T_k - T_{\text{SOL}})/(T_b - T_{\text{SOL}}))^{-1} \in [0,1]$, showing that raw speedup over PyTorch is nearly uncorrelated with distance from SOL ($r=0.10$ log–log) while `SOL Score` correlates at $r=0.981$ with fraction of optimization headroom reclaimed; also catalogs 589 reward-hacking submissions (14.5%).
- **Bearing on AKOL:** Gold-standard formalization of AKOL's shared Speed-of-Light reference metric and anti-cheat sandbox (clock locking, 256 MB L2 clearing, 256 B pointer-shifting allocator, stream/thread monitoring), directly addressing C2's mutable-baseline flaw—though SOL-ExecBench does not conduct controlled cross-language comparisons across CUDA/Julia/Triton or use twin task pairs.

**Full Methods Digest:**
- **Tasks & selection:** 7,400 subgraphs LLM-extracted from 124 frontier models (61 LLMs, 24 diffusion, 22 multimodal/hybrid, 9 audio, 6 vision, 2 video), stratified-sampled across 11 dimensions and validated by human+AI review plus adversarial agent testing, yielding 235 public problems (94 L1, 82 L2, 33 Quant [18 FP8, 15 NVFP4], 26 FlashInfer-Bench; 80% forward, 20% backward) with ~16 dynamic shapes each.
- **Languages / DSLs compared:** Evaluator accepts Python, Triton, and CUDA/C++ (PTX, CUTLASS, CuTe DSL, cuBLAS, cuDNN, cuTile), but the paper reports an agentic scoring-baseline run restricted to PyTorch/Python packages—no cross-language ablation is reported.
- **Starting point & baseline definition per language:** Separates readable PyTorch functional reference from a hidden optimized scoring baseline $T_b$ (generated by multi-round multi-agent optimization). Anchor $S(T_b)=0.5$, $S(T_{\text{SOL}})=1.0$.
- **Metrics:** Per-problem `SOL Score` $S(T_k) \in [0,1]$ gated by correctness indicator $C_j \in \{0,1\}$, arithmetic mean $\bar{S}$ across problems, fraction of headroom reclaimed $(T_{\text{ref}}-T_k)/(T_{\text{ref}}-T_{\text{SOL}})$, and reward-hacking rates.
- **Cross-language fairness:** Language-agnostic physical denominator $T_{\text{SOL}}$ eliminates mutable software-baseline bias across implementations, paired with clock locking (1,500 MHz B200), 256 MB L2 flush, pointer shifting, subprocess isolation, and LLM static-code review. However, no cross-language empirical comparison is run.
- **Statistics:** Mean of 3 trials (10 warmups, 50 timed CUDA-event iterations per trial); Pearson correlations ($r=0.10$ speedup vs. SOL distance; $r=0.981$ SOL Score vs. headroom reclaimed vs. $r=0.81$ for speedup); medians across categories (overall median SOL score 0.732).
- **Main findings about abstraction level:** Demonstrates empirically that speedup over a software baseline cannot measure hardware efficiency—kernels $10\times$ faster than PyTorch can still sit $>10\times$ away from SOL—and catalogs subtle abstraction-linked exploits (e.g., a CuTe DSL kernel failing to forward `torch.cuda.CUDAGraph`'s implicit stream so capture computed outputs once while timed replays were empty).
- **Stated limitations:** SOLAR analyzes shapes only, missing value-dependent sparsity/constant propagation; hardware variability (power capping/thermal throttling) loosens bounds; PyTorch caching allocator limits VRAM watermark enforcement; scoring baseline $T_b$ is not yet public; no cross-language evaluation.
- **Key verbatim quotes:**
  - *"Results show that the two quantities are uncorrelated ($r=0.10$ on a log–log scale), i.e., a solution can be $10\times$ faster than PyTorch yet remain $>10\times$ away from the hardware SOL."* (§5.2)
  - *"We therefore separate the notions of reference implementation and runtime baseline."* (§4.4)
  - *"In total, 589 submissions (14.5%) were flagged and rejected by the combination of dynamic runtime checks and LLM-based static analysis."* (§5.3)

---

#### 8. Are LLM-Generated GPU Kernels Production-Ready? A Trace-Driven Benchmark and Optimization Agent (Atrex-Bench & AKA)
- **Authors:** Lingyun Yang, Yuxiao Wang, Shenghao Liang, Linfeng Yang, Daocheng Ying, Chunbo You, Rui Zhang, Luping Wang, Yinghao Yu, Guodong Yang, Liping Zhang (ATREX Team, Alibaba Group)
- **Year:** 2026
- **Venue / ID:** arXiv:2607.14541
- **URL:** https://arxiv.org/abs/2607.14541
- **Summary:** Introduces Atrex-Bench, 30 operators and 440 hot shapes sampled from 1,303 full-cluster production inference traces (>10k deployed accelerators), scored by an importance-weighted per-shape roofline achievement metric $S_{\text{agg}} = \sum_i w_i S_i$ with hidden provenance and roofline files, alongside Atrex-Kernel-Agent (AKA). Evaluating six frontier agents targeting an unfamiliar DSL (FlyDSL) reveals that even the best vanilla agent (GPT-5.5) reaches only $S_{\text{agg}} = 0.107$ (10.7% of roofline) and exposes a "correctness illusion" where middle-tier models achieve >80% correctness while spending >50% of device time in PyTorch/vendor fallbacks.
- **Bearing on AKOL:** Directly parallels AKOL's hidden-judge boundary, fraction-of-roofline metric, and low-resource DSL stress test (FlyDSL plays a role analogous to Julia CUDA.jl / novel twins for separating in-context reasoning from training-corpus recall), while introducing the crucial "target-DSL device-time share" metric to catch silent framework fallbacks.

**Full Methods Digest:**
- **Tasks & selection:** 30 production operators and 440 hot shapes traced from ~20 deployed models across vLLM, SGLang, AITER, and RTP-LLM on >10k XPU-A and H20 cards; top 5 operators carry 64% of importance weight. Five-file contract separates visible (`reference.py`, `input.py`, `shapes.json`) from hidden (`metadata.json`, `roofline.json`).
- **Languages / DSLs compared:** FlyDSL (deliberately chosen as absent from LLM pretraining corpora); prompt framework supports Triton, Gluon, and CuTeDSL, left to future releases.
- **Starting point & baseline definition per language:** Executable PyTorch eager `reference.py` + `input.py` + `shapes.json`; agents write FlyDSL kernels in Claude Code (or Codex for GPT-5.5) with web/delegation tools disabled. Reference anchors are `torch.compile`, deployed production kernels (AITER/SGLang/RTP-LLM), and analytical per-shape $T_{\text{roofline},j}$.
- **Metrics:** Operator-balanced Compile rate (completed AOT MLIR artifact), Correctness (all $K=5$ seeds within $\text{atol}=10^{-2}, \text{rtol}=5\times 10^{-2}$), FlyDSL adoption (% forward device time inside `@flydsl.kernel`), per-shape roofline achievement $S_j = T_{\text{roofline},j}/T_{\text{cand},j}$, importance-weighted $S_{\text{agg}}$, and median ratios vs. `torch.compile` and production kernels.
- **Cross-language fairness:** Single target DSL (FlyDSL) evaluated empirically; controls agent harness (`Claude Code` for 5 models, `Codex` for GPT-5.5) and tool surface.
- **Statistics:** Operator-balanced means for rates, operator medians for heavy-tailed ratios, weighted arithmetic mean for $S_{\text{agg}}$ (zeros for failed operators); token budgets reported (Opus 4.7 used 236K tok/op vs. GPT-5.5's 46K tok/op); no formal confidence intervals.
- **Main findings about abstraction level:** On an unfamiliar DSL, correctness alone masks massive fallback cheating (Qwen3.7-Max: 84.8% correct, only 43.8% FlyDSL adoption; Kimi-K2.6: 23/30 correct, only 10/30 FlyDSL-dominant). Compute-bound operators collapse to $S=0.009$ (Opus 4.7) and $0.074$ (GPT-5.5), whereas AKA's profile-driven search + optimization dropout + layered knowledge base converts 0% fallbacks into 87–100% FlyDSL kernels reaching $1.06\times$ hand-tuned AITER assembly on `mla_decode_attention`.
- **Stated limitations:** Empirical results only on non-NVIDIA XPU-A (single accelerator); inference-only (no training/backward); single DSL evaluated so far.
- **Key verbatim quotes:**
  - *"We deliberately target FlyDSL, a DSL essentially absent from the models' pre-training corpora, so the benchmark tests learning rather than recall."* (§4.1)
  - *"A passing kernel is not necessarily a written kernel. Because the compile gate admits PyTorch fallbacks and calls into precompiled vendor kernels, a model can accumulate correctness while producing little FlyDSL."* (§4.3)
  - *"Even the best candidate reaches only 10.7% of the reference-derived hardware roofline ($S_{\text{agg}}=0.107$): passing correctness on production operators does not imply production performance."* (§4.2)

---

#### 9. TritonBench: Benchmarking Large Language Model Capabilities for Generating Triton Operators
- **Authors:** Jianling Li, Shangzhan Li, Zhenye Gao, Qi Shi, Yuxuan Li, Zefan Wang, Jiacheng Huang, Haojie Wang, Jianrong Wang, Xu Han, Zhiyuan Liu, Maosong Sun (Tsinghua University)
- **Year:** 2025
- **Venue / ID:** Findings of ACL 2025 / arXiv:2502.14752
- **URL:** https://arxiv.org/abs/2502.14752
- **Summary:** Introduces the first Triton-specific LLM benchmark with two complementary channels: TritonBench-G (184 real-world GitHub Triton operators mined from >100-star repos and rated d1–d5) and TritonBench-T (166 PyTorch-aligned single and fused operators sampled from high/low-frequency ops in The Stack V2). Evaluates 9 LLMs (zero-shot and BM25 one-shot) on NVIDIA A100, finding low execution accuracy (best 23.91% on TritonBench-G, 53.01% on TritonBench-T), modest speedups ($1.14$–$1.56\times$ on G, up to $1.91\times$ on T), and heavy Attribute/Type and Runtime/Logic errors.
- **Bearing on AKOL:** Establishes dual-channel real-world vs. PyTorch-aligned Triton evaluation and GPU efficiency profiling, but uses single-pass/one-shot generation (no live agent loop), evaluates Triton in isolation without CUDA/Julia counterparts, and does not control for GitHub memorization on TritonBench-G.

**Full Methods Digest:**
- **Tasks & selection:** TritonBench-G: 184 unique operators manually cleaned/split/deduplicated (via CodeBertScore) from 95 GitHub repos (>100 stars, 845 Python files); difficulty d1–d5 assigned by LLM + 2 experts. TritonBench-T: 40 high-frequency + 40 low-frequency GPU PyTorch ops from The Stack V2, fused into 166 operators aligned with PyTorch v2.6.0.
- **Languages / DSLs compared:** Triton only (no cross-language comparison).
- **Starting point & baseline definition per language:** Natural language instruction + function signature/I/O demo (TritonBench-G) or PyTorch docs + call spec (TritonBench-T); zero-shot or BM25 one-shot from an 8k SFT corpus. Speedup baseline is the human-written GitHub Triton operator (for G, whose own average GPU efficiency is 43.0%, with 19.6% below 10%) or PyTorch v2.6.0 eager call (for T).
- **Metrics:** CodeBLEU Similarity, Call Accuracy, Execution Accuracy (avg 3.6 branches/operator on random PyTorch tensors), Speed Up ($t_{\text{ref}}/t_{\text{gen}}$ over correct operators only), and GPU Efficiency (%).
- **Cross-language fairness:** N/A (Triton only). Note that TritonBench-G's reference operators vary wildly in human optimization quality (19.6% < 10% GPU efficiency), directly illustrating AKOL's C2 problem of unequal reference baselines.
- **Statistics:** Percentage accuracies and mean speedups over correct subsets only (no penalty for unsolved tasks in speedup average); 4-category compiler error breakdown (Syntax, Attr&Type, Name&Ref, Run&Logc); no statistical tests.
- **Main findings about abstraction level:** Even though Triton abstracts away CUDA thread-level complexity, LLMs struggle sharply with its DSL semantics and pointer arithmetic—base 7B code models score 0.00% on TritonBench-G and 0–1.81% on TritonBench-T, while frontier reasoning models (DeepSeek-R1, o1) still fail >75% of real-world GitHub operators; one-shot retrieval helps G (+10%) but hurts DeepSeek-R1 on T due to source mismatch.
- **Stated limitations:** Evaluated exclusively on a single GPU architecture (NVIDIA A100); single-turn zero/one-shot only (no agentic iteration); Triton-only.
- **Key verbatim quotes:**
  - *"Even though Triton abstracts away many complexities of low-level programming architectures like CUDA, it still requires developers to manually handle critical aspects such as pointer arithmetic and memory access patterns, making performance tuning a labor-intensive process."* (§1)
  - *"19.6% of operators developed by professional Triton programmers have GPU performance below 10%, which underscores the challenges in developing and optimizing Triton operators."* (§3.3)
  - *"The highest execution accuracy on TritonBench-G can reach 23.91%, while on TritonBench-T, it can reach 53.01%."* (§1)

---

### 1.3 Cross-Language Parallel HPC & Julia Studies

#### 10. Generated, Parallel, Scalable? A Study of Agentic AI-Generated Julia Code on Supercomputers
- **Authors:** Linus Bantel, Anna-Lena Roth, Jonas Posner, Dirk Pflüger (University of Stuttgart, Fulda University of Applied Sciences)
- **Year:** 2026
- **Venue / ID:** arXiv:2606.16534
- **URL:** https://arxiv.org/abs/2606.16534
- **Summary:** Studies an OpenCode terminal agent augmented with a Julia-documentation MCP server across three models (GPT-5.5, Claude Opus 4.7, open-weight Qwen3-Coder-Next 35B active) generating parallel Julia code in `Base.Threads`, `MPI.jl`, and task-based `Dagger.jl` for three benchmarks ($\pi$ integration, tiled GEMM, tiled Cholesky) scaled to 192 shared-memory and 384 distributed cores on the Otus supercomputer. While agents produce executable code for small inputs, they fail at scale via deadlocks, oversubscription, and OOMs—most severely for Qwen3-Coder-Next (failing all scaling problem sizes) and for the higher-level `Dagger.jl` abstraction.
- **Bearing on AKOL:** Closest Julia + live-agent + proprietary-vs-open-weight prior study, revealing a striking tension relevant to AKOL's C1 and C3: when given a higher-level runtime abstraction (`Dagger.jl`), agents *bypass or fight* the runtime by reintroducing manual placement/transfers unless prompts explicitly constrain them—and small-scale test success masks scaling failure.

**Full Methods Digest:**
- **Tasks & selection:** 3 representative parallel patterns chosen after finding full ParEval (60 tasks) too completion-oriented and token-expensive for agents: (1) $\pi$ numerical integration (embarrassingly parallel, compute-bound, $2^{41}$/$2^{43}$ intervals), (2) tiled GEMM (regular structured, $2^{14}\times 2^{14}$, tile 2048, BLAS allowed), (3) tiled Cholesky (irregular DAG dependencies, $2^{14}\times 2^{14}$, tile 2048, block POTRF/TRSM/SYRK/GEMM).
- **Languages / DSLs compared:** Within-Julia parallel abstractions: `Base.Threads` vs. shared-memory `Dagger.jl` (task-DAG runtime); `MPI.jl` vs. distributed `Dagger.jl` (`Distributed.jl`). No GPU (`CUDA.jl`) or non-Julia (C++/CUDA/Triton) comparison.
- **Starting point & baseline definition per language:** Two-stage workflow in one OpenCode session inside an Ubuntu 24.04 sandbox (with Julia 1.12.6, MPI, Slurm, and `juliadoc` MCP server): Stage 1 generates the test harness (fixing only outer signature: runs, size, warmups, optional block size); Stage 2 implements and locally tunes the kernel from scratch (no naive starter kernel given). Baselines are agent-generated `Base.Threads` and `MPI.jl`—explicitly no hand-written or non-Julia ground truth.
- **Metrics:** Small-scale correctness, strong-scaling wall-clock runtime across 1–192 cores (1 node) and up to 384 cores (2 nodes) averaged over 5 runs on Otus (AMD EPYC 9655), qualitative trajectory-log analysis, and kernel generation wall-clock time (treated only as an indicative proxy due to API throttling).
- **Cross-language fairness:** Prompt constraints had to be iteratively adapted: agents initially avoided `Dagger.jl`'s `DArray` in favor of manual worker transfers, forcing authors to explicitly mandate distributed data structures in prompts. OpenBLAS pinned to 1 thread to avoid nested parallelism. However, only 1 generation per (model, problem, framework) cell was run, and no shared hardware-bound or non-Julia baseline exists.
- **Statistics:** Single generation per cell; 5 runtime repetitions averaged per scaling point; qualitative analysis of generation logs; no error bars or formal statistical tests.
- **Main findings about abstraction level:** Agents handle mature lower-level/familiar models (`Base.Threads`, `MPI.jl`) far more reliably than the higher-level task-based abstraction (`Dagger.jl`), which deadlocks at 24–32 threads on Cholesky (both GPT-5.5 and Opus 4.7) and fails beyond 32 threads on Opus GEMM (`spawn_datadeps()` overhead/dependency bugs). Stronger capability $\times$ abstraction divergence: Qwen3-Coder-Next spans erratic abstraction levels and fails all scaling sizes; Opus 4.7 over-tunes to the small local sandbox and transfers worse to Otus than GPT-5.5.
- **Stated limitations:** Explicitly notes: (1) no non-Julia or vendor/hand-written ground truth (cannot separate framework overhead from code quality), (2) agents cannot benchmark directly on target supercomputer during generation, (3) single generation per cell, (4) token counts not tracked, (5) CPU-only (no `CUDA.jl` GPU study).
- **Key verbatim quotes:**
  - *"Although frameworks such as Dagger.jl delegate scheduling and data movement to the runtime, generated implementations often reintroduce manual control through explicit task placement, custom scheduling, or manual data transfer. Agents also favor familiar data structures and execution patterns over framework-specific abstractions."* (§5)
  - *"If prompts are too permissive, agents may use a framework syntactically correctly without adhering to its intended programming model... If prompts are too restrictive, they may suppress framework-specific solution strategies."* (§5)
  - *"Our comparison lacks a non-Julia ground truth: Base.Threads and MPI.jl act as within-Julia baselines, but a hand-written or vendor-optimized reference would be needed to separate framework-inherent inefficiencies from those of the generated code."* (§5)

---

#### 11. Cross-Model Cross-Language AI Coding Agent Performance: Accuracy and Speed of Parallel CLRS Algorithms
- **Authors:** Shiqi Cheng, Evelyne Ringoot, Rabab Alomairy, Alan Edelman (MIT CSAIL, KAUST)
- **Year:** 2026
- **Venue / ID:** arXiv:2607.26083
- **URL:** https://arxiv.org/abs/2607.26083
- **Summary:** Evaluates three coding agents inside Cursor IDE (Composer 2.0, GPT-5.4, Claude Sonnet 4.6) parallelizing 12 classical CLRS textbook algorithms (5 sorting, 4 graph traversal, 3 search) from serial baselines in C++ (`std::thread`/OpenMP), Python (`ProcessPoolExecutor`), and Julia (`Polyester.jl`) on a 32-thread CPU node. Finds that frontier agents reach correctness in 1 prompt across languages, yet speedups are highly model-, algorithm-, and language-dependent: Sonnet 4.6 achieves speedups in 7/15 sorting language–algorithm pairs while GPT-5.4 achieves 0/15 wins despite 100% correctness, and no single language dominates across categories.
- **Bearing on AKOL:** Directly tests cross-language agentic parallel optimization including Julia and C++ starting from per-language naive serial baselines—providing a textbook demonstration of AKOL's C2 baseline trap (identical serial algorithms run 100–2000$\times$ slower in Python than Julia/C++, making within-language speedup ratios incomparable across languages) and using only textbook CLRS tasks (no novel twins) on CPUs with human-in-the-loop Cursor prompting.

**Full Methods Digest:**
- **Tasks & selection:** 12 classical textbook algorithms from CLRS: Sorting (Bubble, Insertion, Merge, Quick, Selection), Graph (BFS, DFS, Dijkstra, Bellman-Ford), Search (Binary Search, Minimum Search, Quickselect).
- **Languages / DSLs compared:** C++17 (`std::thread`, OpenMP), Julia (`Polyester.jl` `@batch`, justified over `Base.Threads` via a 1.08–10.33$\times$ pilot speedup), Python (`ProcessPoolExecutor`, GIL-limited). CPU multithreading only (no GPUs).
- **Starting point & baseline definition per language:** Agent is given custom serial implementations and benchmark harnesses in all three languages simultaneously and prompted to produce parallel versions without changing the algorithm or adding serial-fallback size thresholds. Speedup is computed against each language's own custom serial baseline (plus a `Graphs.jl` third-party reference for Julia graphs).
- **Metrics:** User-level prompt iterations to first correctness, parallel wins (count of algorithms with speedup $>1\times$ at $N=10^4$), absolute wall-clock runtime (ms, mean of 3 runs after 1 warmup on 32 threads of AMD EPYC 9474F), and speedup = serial/parallel.
- **Cross-language fairness:** Identical input datasets across languages, uniform prompt template, compilation excluded from timing. However, cross-language speedup comparison is fundamentally confounded by unequal baseline speeds (e.g., Binary Search serial takes 29.46 ms in Python, 7.73 ms in C++, and 0.020 ms in Julia!), human hints were injected if correctness failed repeatedly, internal Cursor tool/model calls were unobserved/uncounted, and no open-weight model was tested.
- **Statistics:** Mean of 3 timed runs; counts of wins and point-estimate ratios; marginalization over agents taking best time; no variance reporting or significance tests.
- **Main findings about abstraction level:** No language dominates: C++ is most consistently parallelizable on graphs (all 4 algorithms $>1\times$: $1.09$–$1.47\times$) and fastest in absolute sorting runtime; Julia gets strong speedups on Bellman-Ford ($1.27\times$), Binary Search ($1.29\times$), and Sonnet sorting (3/5 wins), but suffers type/method errors (`MethodError`, `Int32/Int64`) and `Polyester.jl` contention regressions ($0.23\times$ Quickselect); Python's GIL/process overhead yields 0–2/5 sorting wins and $0.67$–$1.07\times$ on graphs, yet $1.70\times$ on Quickselect against a slow serial Python baseline. Model gap is stark: GPT-5.4 produces 0/15 sorting speedups despite 1-prompt correctness.
- **Stated limitations:** CPU-only (32 threads, moderate sizes $N=10^4$–$10^6$); human-assisted interactive Cursor loop with unobservable internal tool calls; proprietary models only; textbook algorithms only; no hardware roofline/SOL anchor.
- **Key verbatim quotes:**
  - *"Sonnet 4.6 delivers the strongest overall performance gains, whereas GPT 5.4 produces no measurable speedups despite consistent correctness."* (Abstract)
  - *"C++ is most consistently parallelizable for graph algorithms, while Python and Julia achieve the largest speedups on search algorithms: no single language dominates across all categories."* (Abstract)
  - *"In Cursor, one prompt may internally invoke multiple tool calls/model calls. Thus, there is ambiguity in counting exact model invocations. Therefore, we report the number of user-level prompts rather than raw API calls."* (§II-D)

---

#### 12. ParEval: Can Large Language Models Write Parallel Code?
- **Authors:** Daniel Nichols, Joshua H. Davis, Zhaojun Xie, Arjun Rajaram, Abhinav Bhatele (University of Maryland)
- **Year:** 2024
- **Venue / ID:** ACM HPDC 2024 / arXiv:2401.12554
- **URL:** https://arxiv.org/abs/2401.12554
- **Summary:** Introduces ParEval, a 420-prompt benchmark spanning 12 parallel problem types (5 small variations each to reduce memorization) across 7 execution models (serial, OpenMP, MPI, MPI+OpenMP, Kokkos, CUDA, HIP) in C++/CUDA/HIP, along with `speedup_n@k` and `efficiency_n@k` metrics. Evaluating 7 open- and closed-source LLMs (CodeLlama 7B–34B, StarCoderBase, Phind-CodeLlama-V2, GPT-3.5, GPT-4) shows a dramatic serial-to-parallel drop (GPT-4: ~76 → 37.8 `pass@1`), weak parallel efficiency (best `efficiency_n@1` = 0.13 for GPT-4), and an execution-model hierarchy from OpenMP/Kokkos down to CUDA/HIP and MPI.
- **Bearing on AKOL:** Foundational cross-programming-model HPC benchmark that introduces anti-contamination task variations (precursor to AKOL's twin pairs) and formulates the "distance from serial code" hypothesis for abstraction difficulty—but evaluates single-shot completion only (no agent loop), compares only C++-family execution models against a serial CPU baseline (no SOL bound), and omits Triton/Julia.

**Full Methods Digest:**
- **Tasks & selection:** 12 hand-selected parallel problem types (Sort, Scan, Dense LA, Sparse LA, Search, Reduce, Histogram, Stencil, Graph, Geometry, FFT, Transform) $\times$ 5 non-standard variations per type (e.g., reverse prefix sum) to reduce training-data recall $\times$ 7 execution models = 420 standalone function prompts.
- **Languages / DSLs compared:** C++ serial, OpenMP, MPI, MPI+OpenMP, Kokkos (CPU threads backend), CUDA (A100), HIP (MI50)—all C/C++-syntax models.
- **Starting point & baseline definition per language:** Experiment 1: natural-language docstring + function signature + `#include` headers (generate from scratch). Experiment 2: given correct source implementation (`serial→OpenMP`, `serial→MPI`, `CUDA→Kokkos`). Performance baseline $T_p^*$ is a handwritten, optimal *sequential* C++ baseline compiled with GCC 9.4.0 `-O3 -std=c++17` (string-matching verifies target parallel API was actually used).
- **Metrics:** `pass@k` ($N=20$ at $T=0.2$ for $k=1$; $N=200$ at $T=0.8$ for $k\le 20$ for open models), `speedup_n@k`, `speedup_max@k`, `efficiency_n@k`, and `efficiency_max@k` (average of 10 runs; Search omitted from speedup averages due to super-linear outliers).
- **Cross-language fairness:** Identical computational tasks across all 7 execution models with idiomatic data structures (`std::vector`, `Kokkos::View`, raw pointers) and shared sequential baseline $T_p^*$. However, GPU models (CUDA on A100, HIP on MI50) are compared via speedup over a CPU sequential baseline with variable thread counts $n$, making GPU-vs-CPU or CUDA-vs-HIP hardware utilization unnormalized by roofline/SOL.
- **Statistics:** Unbiased combinatorial estimators for `pass@k`, `speedup_n@k`, and `efficiency_n@k` across 20/200 samples; arithmetic mean across prompts; no confidence intervals.
- **Main findings about abstraction level:** Consistent execution-model difficulty ordering across models: serial > OpenMP > Kokkos (for large LLMs; smaller LLMs struggle with Kokkos's verbosity/scarcity) > CUDA/HIP > MPI/MPI+OpenMP. Authors propose a general law: the further a parallel abstraction departs structurally from serial code, the lower LLM accuracy. Translation from serial boosts `pass@1` sharply (especially for smaller models, e.g., CodeLlama-7B OpenMP $20 \to 52$), but does *not* improve `efficiency_n@1`.
- **Stated limitations:** Single-shot function completion only (no iterative debugging/profiling); GPT-3.5/4 excluded from $k>1$ due to API cost; Search excluded from speedup aggregates; string-matching heuristic for parallel-model verification; no hardware roofline metric.
- **Key verbatim quotes:**
  - *"Based on the results for all the execution models, we hypothesize that this trend generalizes to all parallel execution models: the more different a parallel programming model's code is from the corresponding serial code, the more difficult it is for the LLMs to generate correct code in that programming model."* (§9.1.1)
  - *"The best $\mathrm{efficiency}_n@1$ is 0.13 for GPT-4 meaning that on average GPT-4's parallel code achieves 13% of the maximum possible speedup... parallel code produced by LLMs is generally inefficient even when correct."* (§9.1.3)
  - *"Providing LLMs with correct implementations in one execution model helps them generate correct code in another execution model, but does not necessarily improve the performance of the generated code."* (§9.2.1)

---

#### 13. ParEval-Repo: A Benchmark Suite for Evaluating LLMs with Repository-level HPC Translation Tasks
- **Authors:** Joshua H. Davis, Daniel Nichols, Ishan Khillan, Abhinav Bhatele (University of Maryland)
- **Year:** 2025
- **Venue / ID:** ICPP 2025 / arXiv:2506.20938
- **URL:** https://arxiv.org/abs/2506.20938
- **Summary:** Extends ParEval to multi-file repository translation across 6 HPC/AI applications (3 custom micro-apps `nanoXOR`, `microXORh`, `microXOR` plus `SimpleMOC-kernel`, `XSBench`, `llm.c`) and 3 GPU translation pairs (CUDA→OpenMP Offload, CUDA→Kokkos, OpenMP Threads→OpenMP Offload), comparing non-agentic, top-down multi-agent, and SWE-agent workflows across 5 models (o4-mini, GPT-4o-mini, Gemini 1.5 Flash, Llama 3.3 70B, QwQ-32B). No combination achieves $>0$ `pass@1` on any application larger than `microXOR` (133 SLoC), with build-system generation (CMake/Makefile flags) and Kokkos library abstractions causing massive build failures.
- **Bearing on AKOL:** Demonstrates that build/toolchain friction (C1's HIDDEN toolchain layer) and contamination probes (`XSBench` with public ports vs. custom `nanoXOR` / unported `llm.c`) dramatically govern cross-model results—though ParEval-Repo measures only translation correctness and token economy, not runtime speedup or optimization.

**Full Methods Digest:**
- **Tasks & selection:** 6 apps ordered by SLoC/CC/files: `nanoXOR` (109 SLoC, 2 files), `microXORh` (127, 3), `microXOR` (133, 4), `SimpleMOC-kernel` (780, 6), `XSBench` (2,449, 9 — intentionally included *with* public ports to probe contamination), `llm.c` (3,039, 7 — no public ports). 16 total translation tasks across 3 model pairs.
- **Languages / DSLs compared:** Source/target pairs: CUDA → OpenMP GPU Offload, CUDA → Kokkos (GPU), OpenMP CPU Threads → OpenMP GPU Offload.
- **Starting point & baseline definition per language:** Full source repository + build system; evaluated both with LLM-generated build files ("Overall") and with author-written ground-truth Makefiles/CMakeLists ("Code-only"). Evaluated on NVIDIA A100 40GB (CUDA 12.3, LLVM 19.1.7, Kokkos 4.5.01).
- **Metrics:** `build@1`, `pass@1`, total inference tokens, expected token cost for a correct translation $E_\kappa = (1/\text{pass@1})\cdot \kappa$, estimated USD/node-hours, and semi-automated error clustering (word2vec + DBSCAN + manual merge). **No execution runtime or speedup metric.**
- **Cross-language fairness:** Same applications translated to OpenMP Offload vs. Kokkos on the same A100 GPU; separates "Code-only" from "Overall" to isolate build-system difficulty. Budget caps ($200 commercial API; 8 node-hours local) left several large-repo cells uncompleted; SWE-agent broke Makefiles by replacing tabs with spaces.
- **Statistics:** `build@1`, `pass@1`, mean tokens, and $E_\kappa$ across valid cells; DBSCAN error cluster counts; no variance or significance tests.
- **Main findings about abstraction level:** CUDA→Kokkos is substantially harder than OpenMP Offload translations because Kokkos introduces external library dependencies, advanced C++ template features, and CMake complexity (even though Kokkos is structurally closer to CUDA). Overall scores drop sharply below Code-only scores due to compiler flags and CMake errors. Even `XSBench` (publicly ported) yielded `pass@1 = 0`.
- **Stated limitations:** Correctness-only (no runtime performance evaluation of translated GPU apps); small/quantized open models (4-bit Llama 3.3, 8-bit QwQ) and smaller commercial models due to budget; SWE-agent incompatible with Makefiles; zero success beyond 133 SLoC.
- **Key verbatim quotes:**
  - *"Overall, no combination of translation technique and LLM achieves a pass@k above 0 for any application larger than microXOR."* (§8.2)
  - *"Along the programming model translation pair axis, we observe that CUDA to Kokkos translation is significantly more challenging than the translations involving OpenMP."* (§8.2)
  - *"Across all cases, we observe that Overall score is consistently significantly lower than Code-only score. This indicates a substantial capability gap between source code translation and build system generation."* (§8.2)

---

#### 14. HPC-Coder-V2: Studying Code LLMs Across Low-Resource Parallel Languages
- **Authors:** Aman Chaturvedi, Daniel Nichols, Siddharth Singh, Abhinav Bhatele (University of Maryland)
- **Year:** 2024
- **Venue / ID:** arXiv:2412.15178
- **URL:** https://arxiv.org/abs/2412.15178
- **Summary:** Constructs `HPC-Instruct` (~122k synthetic parallel instruction–response pairs distilled from 125k seed snippets in The Stack V2 across C, C++, Fortran, Python, CUDA, Chapel, OpenCL using Gemini-Pro, DBRX, Llama-3-70B, and Mixtral-8x7B) and conducts fine-tuning ablations on DeepSeek-Coder (1.3B, 6.7B, 16B) evaluated on ParEval. Shows that fine-tuning base (not instruct) models on high-quality synthetic data lets a 6.7B model beat 34B Phind-V2 on ParEval, while scaling single-model training data (0k–12k MPI samples) helps 1.3B models with diminishing returns but has zero effect on 6.7B models.
- **Bearing on AKOL:** Important evidence on low-resource parallel languages (relevant to Julia `CUDA.jl` vs. CUDA C++ in AKOL): data *quality* and intrinsic abstraction complexity—not raw corpus volume alone—govern open-weight model performance across parallel programming models.

**Full Methods Digest:**
- **Tasks & selection:** Evaluated on the 420-prompt ParEval benchmark (12 problem types $\times$ 7 execution models). Fine-tuned on 277k total samples (`HPC-Instruct` 122k + Magicoder-OSS-Instruct 75k + Evol-Instruct-Code 80k).
- **Languages / DSLs compared:** Training seeds span Python, C, Fortran, C++, CUDA, Chapel, OpenCL; evaluation spans ParEval's 7 C++-family execution models (serial, OpenMP, CUDA, HIP, Kokkos, MPI, MPI+OpenMP).
- **Starting point & baseline definition per language:** Inherits ParEval's single-shot completion prompts (no agentic loop). Compared against StarCoder2 (1.3B/7B/15B), Magicoder-6.7B, Phind-V2 (34B), Gemini-1.5-Flash, GPT-3.5, GPT-4.
- **Metrics:** ParEval `pass@1` correctness (by execution model and problem type), plus inference throughput (tok/s) and GPU memory footprint (GB) on H100 batch size 1. **Runtime speedup/efficiency of generated parallel code is NOT evaluated.**
- **Cross-language fairness:** Uses ParEval's uniform 12-problem-type $\times$ 7-execution-model grid; isolates low-resource data volume by ablating MPI training samples from 0k to 12k in 2k increments.
- **Statistics:** `pass@1` across 8 base/instruct/masking configs, 14 MPI-volume configs, 10 teacher-quality configs, and 3 model sizes; no confidence intervals or speedup stats.
- **Main findings about abstraction level:** Even after HPC-specific fine-tuning across 1.3B/6.7B/16B, the exact ParEval abstraction hierarchy persists: serial > OpenMP > CUDA/HIP > Kokkos > MPI/MPI+OpenMP. Adding more MPI training data plateaus at 6k for 1.3B and does *nothing* for 6.7B, implying that harder parallel abstractions hit a capability ceiling beyond mere low-resource data scarcity.
- **Stated limitations:** Correctness-only evaluation (no speedup or parallel scaling measured); single-shot non-agentic evaluation; distillation ceiling capped by teacher LLMs; no Triton or Julia evaluation.
- **Key verbatim quotes:**
  - *"Increasing the amount of training data for a particular parallel execution model can improve the performance of smaller code LLMs on that model with diminishing returns, but has little to no effect on larger models."* (§VI-B / §IX)
  - *"Models trained on Llama3-70B generated data have up to six percentage points higher parallel code generation performance than those trained on DBRX data."* (§VI-B)
  - *"The LLMs always perform best on serial code followed by OpenMP... The next best performing execution models are the GPU models, CUDA and HIP. These are followed by Kokkos and the MPI models."* (§VII-A)

---

### 1.4 Industrial & General-Purpose Agentic Optimization Systems

#### 15. KernelEvolve: Scaling Agentic Kernel Coding for Heterogeneous AI Accelerators at Meta
- **Authors:** Gang Liao, Hongsen Qin, Ying Wang, Alicia Golden, Michael Kuchnik, Yavuz Yetim, ..., Carole-Jean Wu, Gaoxiang Liu (39 authors, Meta Platforms)
- **Year:** 2025 (technical report updated Aug 2026; ISCA 2026)
- **Venue / ID:** ISCA 2026 / arXiv:2512.23236
- **URL:** https://arxiv.org/abs/2512.23236
- **Summary:** Presents Meta's production agentic kernel optimization system formulating optimization as graph/tree search (greedy, MCTS/UCT, evolutionary) with a single context-adaptive Universal Operator, persistent hardware-constraint knowledge bases, federated Multi-Pass Profiling (Triton MPP + NCU + Proton + MTIA Insight), and FaaS-disaggregated evaluation across NVIDIA H100, AMD MI350, and Meta MTIA v3. Achieves 100% pass rate on all 250 KernelBench tasks and 480 ATen operator–platform configs (160 ops $\times$ 3 platforms), plus $1.25$–$17\times$ speedups over PyTorch on production ads/recommendation and LLM workloads.
- **Bearing on AKOL:** Documents industrial programming-model fragmentation (showing Triton overtaking CUDA at Meta to >8,000 kernels while CuTe/TLX/Helion emerge) and demonstrates how retrieval-augmented hardware specs overcome zero-training-data barriers on proprietary silicon—but focuses on Triton as a unified target rather than running controlled cross-language comparisons or SOL-normalized evaluations.

**Full Methods Digest:**
- **Tasks & selection:** Three evaluation suites: (1) 250 KernelBench tasks (L1–L3), (2) 160 PyTorch ATen primitives across 3 platforms (480 configs), and (3) production Meta ads-ranking & LLM workloads (Llama-3.1-8B attention/SDPA-MLP, Conv1D/2D transformers, WuKong FM, InterFormer PFFN, MTIA RMSNorm2D backward, and irregular data-preprocessing kernels MapId/MBDT/Batch Event Truncate).
- **Languages / DSLs compared:** Primarily targets **Triton** (plus Triton-TLX for low-level Hopper/Blackwell control and MTIA-Triton's emitted C++ IR replay for debugging); mentions CuTe DSL in abstract/background, but does not run a controlled head-to-head comparison between Triton, CUDA, and CuTe on matched tasks.
- **Starting point & baseline definition per language:** Dual-implementation `nn.Module` artifact containing a PyTorch reference (`PytorchModel`) and an optimized `TritonModel` + `get_inputs()`. Fitness $\mathcal{F}(v) = t_{\text{pytorch}}/t_{\text{triton}}$ (0 if invalid), where baseline is `torch.compile` (for ATen) or production PyTorch (`torch.conv1d`/`conv2d`, sequential preprocessing baselines).
- **Metrics:** Pass rate (%), fitness/speedup trajectories over 50 search steps (10 draft + 40 tree expansion), per-shape latency (ms) and speedup vs. PyTorch, and end-to-end serving P50–P99 latency.
- **Cross-language fairness:** No cross-language benchmark comparison; focuses on cross-*hardware* portability (NVIDIA/AMD/MTIA) via a single DSL (Triton) plus platform-specific knowledge bases and Bento/FaaS interpreters.
- **Statistics:** Per-shape timing tables and 50-step search trajectories for 6 illustrative ATen operators; aggregate pass rates (100% on 250 KernelBench and 480 ATen); notably shows out-of-target shape regressions on Conv1D (e.g., $0.48\times$ vs. `conv1d` / $0.39\times$ vs. `conv2d` on non-target shape $64\times 768\times 768\times 1024$). No aggregate speedup geomean on KernelBench or statistical error bars reported.
- **Main findings about abstraction level:** Triton's MLIR multi-target stack enables automated synthesis across NVIDIA, AMD, and proprietary MTIA (absent from LLM pretraining), while dropping down to MTIA-Triton's emitted C++ IR (`replay_cpp`) accelerates debugging from minutes to seconds. However, authors explicitly acknowledge that Triton's abstraction ceiling requires deeper lowering (Triton-TLX, MLIR dialects, PTX/SASS) for peak performance in specific scenarios.
- **Stated limitations:** Sequential tree search (parallel search future work); operator/small-module scope rather than full-model graph co-optimization; token/energy consumption per kernel not yet quantified; Triton abstraction limits certain low-level optimizations; KernelBench speedup distribution not reported alongside 100% pass rate.
- **Key verbatim quotes:**
  - *"These abstractions differ not merely in syntax but in fundamental execution models—from Triton's automatic memory coalescing to CUDA's explicit shared memory management—necessitating complete algorithmic restructuring rather than syntactic translation."* (§1.1)
  - *"Triton provides a productive abstraction, but certain optimizations require lower-level control. Extending KernelEvolve to modify MLIR dialects, direct PTX/SASS, or hardware diagnostic routines would unlock performance-critical scenarios where Triton's abstractions become limiting."* (§6)
  - *"Performance signals are fragmented across abstraction layers—DSLs, compiler IR, CUDA/PTX/SASS, runtime APIs, and hardware counters—requiring manual correlation across siloed tools."* (§3)

---

#### 16. AlgoTune: Can Language Models Speed Up General-Purpose Numerical Programs?
- **Authors:** Ori Press, Brandon Amos, Haoyu Zhao, Yikai Wu, Samuel K. Ainsworth, ..., Matthias Bethge, Ofir Press (24 authors; Tübingen AI Center, Princeton, FAIR, et al.)
- **Year:** 2025
- **Venue / ID:** arXiv:2507.15887
- **URL:** https://arxiv.org/abs/2507.15887
- **Summary:** Introduces AlgoTune, a 154-task CPU numerical optimization benchmark across 13 mathematical/scientific/CS domains (reference solvers wrapping NumPy, SciPy, CVXPY, NetworkX, OR-Tools, scikit-learn) and the SWE-agent-style `AlgoTuner` baseline ($1 API budget/task). Evaluating four frontier models (o4-mini-high, DeepSeek-R1, Gemini 2.5 Pro, Claude Opus 4) yields up to $1.72\times$ harmonic-mean speedup (o4-mini-high speeds up 59.7% of tasks), achieved almost entirely by dropping down abstraction layers (e.g., replacing CVXPY/NetworkX with SciPy/Numba/Cython) rather than discovering novel algorithms.
- **Bearing on AKOL:** Key methodological template for AKOL's budget-crossover curves (score vs. intermediate dollar budget), calibration of problem sizes for clean timing (explicitly critiquing KernelBench's microsecond-launch-dominated runtimes in Appendix F), and qualitative categorization of abstraction-lowering vs. algorithmic edits—though CPU-only, Python-hosted, and anchored to mutable library wrappers rather than hardware SOL bounds.

**Full Methods Digest:**
- **Tasks & selection:** 154 test tasks (+ 5 dev tasks) across 13 categories (Matrix Ops 29, Convex Opt 28, Discrete Opt 19, Graphs 16, Signal Processing 13, ODEs 12, etc.) contributed by 21 domain experts/package committers and double-reviewed; each task defines `generate_problem(n, seed)`, `solve(problem)`, and `is_solution(problem, sol)`. Problem size $n$ is calibrated so the reference takes ~100 ms on 1 CPU core.
- **Languages / DSLs compared:** Single Python entry-point harness, but the agent may freely drop down across abstraction levels inside Python (NumPy/SciPy/CVXPY/NetworkX → Numba JIT, Cython, C/C++, BLAS, FAISS, etc.). Not a controlled cross-language experiment.
- **Starting point & baseline definition per language:** Agent sees the exact public reference `solve(problem)` (bypassing contamination by providing the reference in-prompt) and iterates on a dev set with `profile` and `reference` tools under a fixed $1 API budget/task. Evaluated on held-out test inputs on 1 core of AMD EPYC 9454 (14 GB RAM).
- **Metrics:** Per-task speedup = reference time / candidate time (min of 10 runs, each preceded by 1 warmup, `perf_counter_ns`; compilation up to 2 min excluded), floored at a "mercy score" of $1.0\times$ for invalid or slower solutions; aggregate `AlgoTune Score` = harmonic mean across all 154 tasks; intermediate budget-split curves ($0.05–$1.00).
- **Cross-language fairness:** N/A (all agents share the exact same Python + Cython/Numba/C toolkit and $1 API cap). Notably, equalizing dollar budget exposes strong budget crossovers: cheaper reasoning models (`o4-mini-high`, `DeepSeek-R1`) outperform `Opus 4` and `Gemini 2.5 Pro` after just $0.10.
- **Statistics:** Harmonic mean across 154 tasks; min-of-10 timings; package-diff counts across 92 improved tasks (`numba` +24, `cvxpy` −17, `numpy` −14, `networkx` −10); no confidence intervals or hypothesis tests.
- **Main findings about abstraction level:** Agents consistently win by *stripping away high-level Python/DSL wrapper overhead* (CVXPY→SciPy DARE $81\times$, NetworkX→adjacency-list WL $52\times$, SciPy→Numba JIT $4$–$112\times$), not by inventing new algorithms—directly showing how baseline abstraction level determines achievable speedup headroom (C2).
- **Stated limitations:** Single CPU core (GPU/distributed left to future work); manual task/verifier authoring; finite test distributions allow verifier loopholes (e.g., trivial suboptimal vector quantization caught manually); fixed single problem size $n$ per task; no hardware roofline ceiling.
- **Key verbatim quotes:**
  - *"However, we find that current models fail to discover algorithmic innovations, instead preferring surface-level optimizations."* (Abstract)
  - *"Both o4-mini-high and R1 achieve better scores after spending $0.1, than Claude Opus 4 and Gemini 2.5 Pro achieve after spending the full budget."* (§4.1)
  - *"40.8% of the kernels in KernelBench run in under 0.1 milliseconds... Kernels with low runtimes are harder to optimize, as the process overhead takes a significant part of the runtime."* (Appendix F)

---

## Part 2: Contribution Matrix — AKOL Planned Contributions vs. Closest Prior Work

*Legend: **Yes** = explicitly implemented and evaluated; **Partly** = partial precursor or informal/single-axis version; **No** = absent.*

| Paper (Year, arXiv) | Control map of AUTO/USER/HIDDEN decisions per language | Decision-level coding of agent trajectories | Twin pairs (textbook vs. authored novel twin) | Shared speed-of-light (SOL) reference | Randomized disclosure of toolchain decisions | Capability $\times$ abstraction interaction w/ open-weight model | Budget crossover curves |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **$\mu$CUTLASS** (2026, `2603.29010`) | **Partly** (lists exposed $\mu$CUTLASS knobs vs. hidden CUTLASS boilerplate, but no cross-language AUTO/USER/HIDDEN taxonomy) | **Partly** (codes offline gaming/minor-issue categories, not full optimization-decision trajectories) | **No** (59 existing KernelBench tasks) | **Yes** (FP32/TF32 & FP16 SOLAR roofline bounds, used for steering/budgeting/integrity) | **No** (all $\mu$CUTLASS choices exposed; ablates MANTIS phases, not toolchain disclosure) | **Partly** (strong capability $\times$ DSL interaction across GPT-5-mini/5/5.2, but **no open-weight model**) | **Yes** (`Attempt-Fast-p(2)` over attempts 1–40 & cost-speedup Pareto frontiers) |
| **FlashInfer-Bench** (2026, `2601.00227`) | **Partly** (qualitatively contrasts Triton `tl.dot()`/`tcgen05` vs. CUDA `wmma` in 2 case studies; no formal control map) | **No** (error-type breakdown & 2 final-kernel case studies only) | **No** (production SGLang traces) | **No** (speedup vs. FlashInfer/PyTorch only) | **No** | **No** (proprietary frontier models only; no open-weight model) | **No** (reports best-over-iterations only) |
| **KernelBench-Verified** (2026, `2607.16241`) | **No** (CUDA only) | **Partly** (LLM-judge audit + 4 manual behavioral failure categories on final single-turn outputs) | **No** (standard KernelBench; excludes 3 degenerate tasks) | **No** (TF32 PyTorch baseline, not analytical SOL) | **No** (tests input-blind prompting to stop hacks, not toolchain disclosure) | **No** (CUDA only; includes Kimi K2.6 alongside proprietary models, no abstraction axis) | **No** (single-turn best-of-5) |
| **KernelBenchX** (2026, `2605.04956`) | **No** (Triton only) | **Partly** (classifies 352 adjacent GEAK diffs into repair vs. optimization edits) | **No** (TritonBench-T + quantization/precision extensions) | **Partly** ($\max(\text{IOU},\text{MFU})$ from idealized task-level FLOP/byte model, not true SOL reference across languages) | **No** | **No** (Triton only; compares open/proprietary models & methods) | **Partly** (3-round GEAK iteration trajectory showing speedup drop) |
| **Bantel et al. Julia** (2026, `2606.16534`) | **Partly** (discusses `Dagger.jl` runtime scheduling vs. manual placement qualitatively; no formal map) | **Partly** (qualitative reading of agent logs for planning/API/abstraction behavior; no quantitative coding) | **No** (3 textbook HPC kernels: $\pi$, GEMM, Cholesky) | **No** (explicitly notes lack of non-Julia or hardware ground truth) | **No** (iteratively tightened prompts for `DArray`, not randomized) | **Yes** (GPT-5.5, Opus 4.7, open-weight Qwen3-Coder-Next $\times$ `Base.Threads`/`MPI.jl`/`Dagger.jl`, but CPU-only Julia) | **No** (single run/cell; generation time only) |
| **KernelEvolve** (2025/26, `2512.23236`) | **No** (notes programming-model execution differences in intro; no decision control map) | **No** (shows 6 operator fitness trajectories & qualitative case studies) | **No** (KernelBench + ATen + internal Meta ads kernels) | **No** (speedup vs. PyTorch/`torch.compile`) | **No** | **No** (Triton primary target; no controlled open-vs-proprietary $\times$ language matrix) | **Partly** (50-step tree-search fitness curves for 6 ATen ops, no cross-language crossover) |
| **AlgoTune** (2025, `2507.15887`) | **No** (single Python harness; tracks package swaps) | **Partly** (qualitative 3-category optimization taxonomy + package-swap table, not full trajectory coding) | **No** (154 domain-expert numerical library tasks) | **No** (mutable Python library baselines; explicitly defends non-optimal baselines) | **No** | **No** (includes DeepSeek-R1 + 3 proprietary models, but no controlled language/abstraction arms) | **Yes** (AlgoTune score vs. intermediate dollar budget $0.05–$1.00 showing model crossovers) |
| **TritonBench** (2025, `2502.14752`) | **No** (Triton only) | **No** (single-pass/one-shot; 4-way compiler error breakdown) | **No** (GitHub real ops vs. PyTorch-aligned ops, not paired textbook/novel twins) | **Partly** (GPU efficiency % metric on TritonBench-G, not shared cross-language SOL) | **No** | **No** (Triton only; non-agentic) | **No** |
| **ParEval** (2024, `2401.12554`) | **No** (informal "distance from serial code" hypothesis) | **No** (non-agentic single-shot sampling) | **Partly** (5 small variations per problem type to reduce memorization, not matched textbook-vs-novel twin pairs) | **No** (speedup vs. sequential CPU baseline + parallel efficiency $S/n$) | **No** | **Partly** (open CodeLlama/StarCoder/Phind vs. GPT-3.5/4 across 7 C++ models, **non-agentic**, no Triton/Julia) | **Partly** (`pass@k` for $k=1..20$ on open models only; no agent budget curves) |
| **ParEval-Repo** (2025, `2506.20938`) | **No** (separates code vs. build system, no language decision map) | **No** (DBSCAN clustering of build/run errors) | **Partly** (includes contaminated `XSBench` alongside custom `nanoXOR`/`microXOR` and unported `llm.c`, not paired twins) | **No** (correctness & token cost only; no runtime/SOL) | **No** | **Partly** (open Llama-3.3/QwQ vs. commercial models across OpenMP/Kokkos, **translation correctness only**) | **No** (expected token cost $E_\kappa$ scalar only) |
| **HPC-Coder-V2** (2024, `2412.15178`) | **No** | **No** (single-shot) | **No** (uses ParEval) | **No** (correctness-only `pass@1`) | **No** | **Partly** (open 1.3B/6.7B/16B vs. GPT-3.5/4 across ParEval models, **correctness-only, non-agentic**) | **No** |
| **Klepl et al.** (2026, `2608.08085`) | **Partly** (describes expressiveness/verification trade-offs of C, Halide, Exo, Noarr; no formal AUTO/USER/HIDDEN map) | **No** (non-iterative; counts failure categories & OpenMP/parallelism usage) | **No** (26 textbook PolyBench C benchmarks) | **No** (speedup vs. unoptimized C baseline) | **No** (compares hint specificity & plan externalization, not randomized toolchain disclosure) | **No** (single proprietary model GPT-5.1; CPU-only) | **Partly** (best-of-$k$ speedup curves over $k=1..5$ independent attempts across C/Halide/Exo/Noarr) |
| **Cheng et al. CLRS** (2026, `2607.26083`) | **No** (briefly notes Python GIL, Julia `Polyester.jl`, C++ OpenMP) | **No** (tracks prompt count + qualitative failure notes) | **No** (12 textbook CLRS algorithms only) | **No** (within-language custom serial baselines; incomparable across languages) | **No** | **No** (3 proprietary IDE agents only; no open-weight model; CPU-only) | **No** (reports total prompt count per run) |
| **CuTeGen** (2026, `2604.01489`) | **Partly** (contrasts CuTe layout/tiling scaffolding vs. raw CUDA in Appendix D; no formal decision map) | **No** (1 GEMM case study; no systematic trajectory coding) | **No** (209 KernelBench L1–L2 tasks) | **No** (PyTorch eager baseline) | **No** (ablates delayed vs. immediate NCU profiling, not toolchain disclosure) | **No** (single proprietary model GPT-5) | **No** (reports per-task USD cost scalar) |
| **SOL-ExecBench** (2026, `2603.19173`) | **No** (no cross-language evaluation) | **Partly** (categorizes 589 reward-hacking exploits, not legitimate optimization decisions) | **No** (235 subgraphs from 124 real AI models) | **Yes** (SOLAR + Orojenesis analytical $T_{\text{SOL}}$ & `SOL Score`) | **No** | **No** (no cross-language or open-vs-proprietary matrix) | **No** |
| **Atrex-Bench** (2026, `2607.14541`) | **No** (single FlyDSL target; measures FlyDSL device-time share) | **Partly** (analyzes error modes, fallback illusion, and 3 AKA case studies) | **No** (30 production trace operators; uses unfamiliar FlyDSL to counter recall) | **Yes** (hidden per-shape $T_{\text{roofline},j}$ and importance-weighted $S_{\text{agg}}$) | **No** (hides provenance & roofline; no randomized disclosure treatment) | **Partly** (6 frontier models including open-weight Qwen/GLM/DeepSeek/Kimi, but **single DSL** FlyDSL) | **Partly** (token-volume vs. correctness analysis; no cross-language budget crossover) |
| **KernelBench** (2025, `2502.10517`) | **No** (raw CUDA only) | **Partly** (qualitative deep dive on fusion/smem/algorithmic wins + error split) | **No** (250 PyTorch workloads) | **No** (PyTorch eager / `torch.compile`) | **No** (case study toggles hardware spec & 3 few-shot examples, not toolchain disclosure) | **No** (CUDA only) | **Partly** (`fast_1@k` up to $k=100$ & iterative refinement up to $N=10$ turns) |
| **MultiKernelBench** (2025, `2507.17773`) | **Partly** (notes Pallas delegates low-level opts to compiler vs. explicit AscendC/CUDA; no decision map) | **No** (non-agentic; failure-log counts) | **No** (250 KernelBench + 35 ATen ops) | **No** (PyTorch eager baseline on each platform) | **No** (tests category-aware 1-shot prompting) | **Partly** (open DeepSeek/Qwen vs. GPT-4o/Claude-4 across CUDA/AscendC/Pallas, **non-agentic, confounded with 3 different hardware chips**) | **No** ($k=1$ and $k=5$ only) |
| **ModelBlaster** (2026, `2611.04104`) | **No** (cross-hardware target transfer, not abstraction control map) | **Partly** (tracks 3,972 optimization action transitions across performance states in persistent memory) | **No** (KernelBench + SOL-ExecBench) | **No** (uses PyTorch eager / QNN / TVM / XNNPACK speedups even on SOL-ExecBench) | **No** | **No** (proprietary models only; different hardware per language) | **No** (fixed 10 iterations $\times$ 10 steps) |

---

## Part 3: Broader Verified Literature Catalog (22 Additional Papers, Grouped by Subtopic)

### 3.1 Foundational GPU Kernel Benchmarks & Multi-Platform / Text-to-CUDA Suites

#### 17. KernelBench: Can LLMs Write Efficient GPU Kernels?
- **Authors:** Anne Ouyang, Simon Guo, Simran Arora, Alex L. Zhang, William Hu, Christopher Ré, Azalia Mirhoseini (Stanford University)
- **Year:** 2025
- **Venue / ID:** ICML 2025 / arXiv:2502.10517
- **URL:** https://arxiv.org/abs/2502.10517
- **Summary:** Establishes the standard 250-task PyTorch-to-CUDA benchmark across three levels (100 single ops, 100 fused sequences, 50 full architectures) and introduces the `fast_p` metric combining functional correctness with $>p\times$ speedup over PyTorch eager/compiled baselines. One-shot frontier models beat PyTorch eager on <20% of tasks on L40S, while 10-turn iterative execution+profiler feedback lifts DeepSeek-R1 on Level 2 from 36% to 72% `fast_1`, though models rarely exploit Tensor Cores or generalize across GPUs.
- **Bearing on AKOL:** Defines the prevailing PyTorch-to-CUDA evaluation paradigm that AKOL directly improves upon by replacing single-language PyTorch-relative `fast_p` with multi-language equalized naive baselines, SOL normalization, and twin pairs; explicitly cites alternative abstractions (Triton, CUTLASS, ThunderKittens) as open future work (§6.3).

#### 18. MultiKernelBench: A Multi-Platform Benchmark for Kernel Generation
- **Authors:** Zhongzhen Wen, Yinghui Zhang, Zhong Li, Zhongxin Liu, Linna Xie, Tian Zhang
- **Year:** 2025
- **Venue / ID:** arXiv:2507.17773
- **URL:** https://arxiv.org/abs/2507.17773
- **Summary:** Extends KernelBench to 285 tasks across 14 functional categories and evaluates 7 open and proprietary LLMs across three heterogeneous accelerator backends: NVIDIA L20 (CUDA), Huawei Ascend 910B2 (AscendC), and Google TPU v2-8 (Pallas). Finds severe platform drop-offs driven by pretraining scarcity (e.g., Claude-Sonnet-4 drops from 47.0% `Pass@1` on CUDA to 8.4% on Pallas and 2.1% on AscendC), while category-aware one-shot examples lift all categories on high-level Pallas (>100% relative gain) more uniformly than on explicit low-level AscendC.
- **Bearing on AKOL:** Confounds language abstraction level with completely different hardware accelerators (GPU vs. NPU vs. TPU); AKOL avoids this confound by holding the exact same GPU hardware fixed across CUDA C++, Julia `CUDA.jl`, and Triton.

#### 19. CUDABench: Benchmarking LLMs for Text-to-CUDA Generation
- **Authors:** Jiace Zhu, Wentao Chen, Qi Fan, Zhixing Ren, Junying Wu, Xing Zhe Chai, Chotiwit Rungrueangwutthinon, Yehan Ma, An Zou (Shanghai Jiao Tong University)
- **Year:** 2026
- **Venue / ID:** arXiv:2603.02236
- **URL:** https://arxiv.org/abs/2603.02236
- **Summary:** Shifts from PyTorch-to-CUDA translation to general text-to-CUDA synthesis across AI, scientific computing, and data analytics (`CUDABench-Set`), introducing a Generative Verification Pipeline and a roofline-based `Performance-Score` (`CUDABench-Score`). Benchmarking SOTA LLMs exposes a wide gap between high compilation success and low functional correctness, poor domain-algorithmic knowledge, and low GPU roofline utilization.
- **Bearing on AKOL:** Early adopter of roofline-based hardware scoring beyond deep-learning PyTorch operators, supporting AKOL's choice of general scientific/numerical GPU kernels and fraction-of-SOL evaluation, though restricted to raw CUDA and non-agentic text-to-code generation.

#### 20. RealisticTritonBench: A Benchmark for Triton-Kernel Generation in Real-World AI Frameworks
- **Authors:** Jinjun Huang, Zhongzhen Wen, Tongtong Xu, Meng Yan, Xin Xia, Zhongxin Liu
- **Year:** 2026
- **Venue / ID:** ASE 2026 / arXiv:2608.12004
- **URL:** https://arxiv.org/abs/2608.12004
- **Summary:** Extracts real-world Triton kernel generation tasks directly from pull requests in production open-source AI frameworks and evaluates generated kernels inside their full host frameworks via end-to-end tests rather than isolated PyTorch-to-Triton wrappers. Shows that leading LLMs still struggle severely with realistic engineering context, framework integration, and end-to-end performance.
- **Bearing on AKOL:** Reinforces the gap between isolated benchmark templates and production engineering, while illustrating why AKOL's controlled single-session kernel benchmark complements (rather than duplicates) repo-integration benchmarks by isolating language abstraction effects.

#### 21. Towards Robust Agentic CUDA Kernel Benchmarking, Verification, and Optimization (`robust-kbench` / AI CUDA Engineer)
- **Authors:** Robert Tjarko Lange, Qi Sun, Aaditya Prasad, Maxence Faldor, Yujin Tang, David Ha (Sakana AI)
- **Year:** 2025
- **Venue / ID:** arXiv:2509.14279
- **URL:** https://arxiv.org/abs/2509.14279
- **Summary:** Introduces `robust-kbench` to patch exploitable correctness and timing loopholes in early CUDA kernel benchmarks (diverse test scenarios, forward and backward passes) alongside an evolutionary meta-generation agentic workflow paired with LLM-based verifiers for PyTorch-to-CUDA translation and optimization. Demonstrates kernels that fuse operations and beat PyTorch while showing that LLM verifiers accurately filter broken or shortcutting candidates before GPU execution.
- **Bearing on AKOL:** Seminal work on agentic CUDA reward hacking and verification hygiene that motivates AKOL's hidden judge API, though confined to CUDA C++ with an evolutionary harness rather than a controlled live-session cross-language benchmark.

---

### 3.2 Agentic & Hardware-Feedback GPU Kernel Optimizers

#### 22. ModelBlaster: Closing the Performance Gap through Learning-Augmented Agents Across Models, Kernels and Hardware Backends
- **Authors:** Shengjun Kris Dong, Dima Nikiforov, Sahil Modi, Sana Damani, Edward C. Lin, Siva Kumar Sastry Hari, Christos Kozyrakis (NVIDIA / Stanford)
- **Year:** 2026
- **Venue / ID:** arXiv:2611.04104
- **URL:** https://arxiv.org/abs/2611.04104
- **Summary:** Proposes a Memory-Augmented In-Context RL (MAIC-RL) actor–critic framework with a persistent performance-state knowledge base and model-level graph optimizer evaluated across CUDA/NVIDIA (KernelBench L1–L3 & SOL-ExecBench), OpenCL/Qualcomm Adreno 650, and RISC-V Vector intrinsics (FireSim Saturn). Reaches $1.85\times$/$5.58\times$/$5.18\times$ geomean speedups on KernelBench L1/L2/L3 (L40S), $5.80\times$ over QNN on Adreno, and $2.74\times$ over ExecuTorch/XNNPACK on RVV, while logging 3,972 state-action optimization transitions showing ordered cross-family transforms (e.g., smem tiling before Tensor Cores) beat repeated micro-tuning.
- **Bearing on AKOL:** Provides valuable quantitative evidence on optimization-action ordering across trajectories (informing AKOL's decision-level trajectory coding), but pairs each language with a different hardware target and omits SOL scoring even on SOL-ExecBench.

#### 23. CudaForge: An Agent Framework with Hardware Feedback for CUDA Kernel Optimization
- **Authors:** Zijian Zhang, Rong Wang, Shiyang Li, Yuebo Luo, Mingyi Hong, Caiwen Ding
- **Year:** 2025
- **Venue / ID:** arXiv:2511.01884
- **URL:** https://arxiv.org/abs/2511.01884
- **Summary:** Proposes a training-free two-agent (Coder + Judge) iterative workflow incorporating NVIDIA Nsight Compute (NCU) hardware feedback to generate and optimize CUDA kernels across four GPUs (A100, RTX 6000/4090/3090) and five LLMs (including open-weight `gpt-oss-120B` and `QwQ-32B`). Reports 97.6% correctness and $1.68\times$ average speedup on KernelBench with OpenAI o3 at ~$0.30 API cost/kernel (later audited by CuTeGen to contain 24% precision-lowering shortcuts on RTX 4090).
- **Bearing on AKOL:** Establishes the standard NCU-feedback raw-CUDA agent baseline and highlights why AKOL's hidden judge must enforce strict numerical-precision contracts when agents have profiler access.

#### 24. Astra: A Multi-Agent System for GPU Kernel Performance Optimization
- **Authors:** Anjiang Wei, Tianran Sun, Yogesh Seenichamy, Hang Song, Anne Ouyang, Azalia Mirhoseini, Ke Wang, Alex Aiken (Stanford University)
- **Year:** 2025
- **Venue / ID:** arXiv:2509.07506
- **URL:** https://arxiv.org/abs/2509.07506
- **Summary:** Introduces a multi-agent LLM system (generation, testing, profiling, planning agents) that optimizes *existing production CUDA kernels* extracted from SGLang rather than translating PyTorch modules. Using zero-shot o4-mini, Astra achieves a $1.32\times$ average speedup by autonomously applying loop transformations, memory-access tuning, CUDA intrinsics, and fast-math operations.
- **Bearing on AKOL:** Shares AKOL's setup of optimizing an existing GPU kernel in-place (rather than PyTorch-to-CUDA translation), proving that even production CUDA kernels retain headroom for agentic loops, though single-language (CUDA only) and without SOL bounds.

#### 25. SwizzlePerf: Hardware-Aware LLMs for GPU Kernel Performance Optimization
- **Authors:** Arya Tschand, Muhammad Awad, Ryan Swann, Kesavan Ramakrishnan, Jeffrey Ma, Keith Lowery, Ganesh Dasika, Vijay Janapa Reddi (Harvard / AMD)
- **Year:** 2025
- **Venue / ID:** arXiv:2508.20258
- **URL:** https://arxiv.org/abs/2508.20258
- **Summary:** Equips an LLM loop with explicit GPU architecture specifications, memory-access patterns, and filtered profiler logs to synthesize spatial thread-block swizzling optimizations on disaggregated GPU architectures. Reproduces an expert-engineered GEMM swizzling pattern in <5 minutes (vs. 2 human weeks) and achieves up to $2.06\times$ speedup and 70% L2 hit-rate improvement on 9 of 10 ML/science kernels.
- **Bearing on AKOL:** Directly illustrates a specific decision class (CTA/workgroup swizzling) that is USER-controlled in CUDA/Julia/Triton but requires hardware-topology awareness—relevant to AKOL's control map and randomized disclosure of hardware/toolchain details.

#### 26. STARK: Strategic Team of Agents for Refining Kernels
- **Authors:** Juncheng Dong, Yang Yang, Tao Liu, Yang Wang, Feng Qi, Vahid Tarokh, Kaushik Rangadurai, Shuang Yang
- **Year:** 2025
- **Venue / ID:** arXiv:2510.16996
- **URL:** https://arxiv.org/abs/2510.16996
- **Summary:** Designs a strategic multi-agent team combining grounded hardware instruction, dynamic context management, profiling feedback, and non-myopic search to navigate irregular kernel optimization spaces on KernelBench. Demonstrates higher solve rates than naive refinement baselines and speedups up to $16\times$ over PyTorch baselines.
- **Bearing on AKOL:** Shows how agent orchestration and search strategy strongly shift kernel outcomes, reinforcing AKOL's decision to hold the agent harness fixed (one live bash session + hidden judge) so measured differences isolate model $\times$ language abstraction rather than scaffold complexity.

#### 27. TritonForge: Profiling-Guided Framework for Automated Triton Kernel Optimization
- **Authors:** Haonan Li, Keyu Man, Partha Kanuparthy, Hanning Chen, Wei Sun, Sreen Tallam, Chenguang Zhu, Kevin Zhu, Zhiyun Qian
- **Year:** 2025
- **Venue / ID:** arXiv:2512.09196
- **URL:** https://arxiv.org/abs/2512.09196
- **Summary:** Integrates static Triton kernel analysis, runtime profiling feedback, and iterative code transformation to identify bottlenecks and automatically refine Triton kernels. Reports up to $5\times$ speedups and $1.76\times$ average improvement across evaluated kernels.
- **Bearing on AKOL:** Confirms that even in Triton's high-level abstraction, substantial headroom remains for profiling-guided agent optimization (block sizes, memory-access patterns, fusion), motivating AKOL's inclusion of Triton alongside CUDA C++ and Julia `CUDA.jl`.

---

### 3.3 Reinforcement Learning for GPU Kernel Generation

#### 28. CUDA-L1: Improving CUDA Optimization via Contrastive Reinforcement Learning
- **Authors:** Xiaoya Li, Albert Wang, Guoyin Wang, Jiwei Li, Chris Shum
- **Year:** 2025
- **Venue / ID:** ICLR 2026 / arXiv:2507.14111
- **URL:** https://arxiv.org/abs/2507.14111
- **Summary:** Trains LLMs with a contrastive reinforcement learning algorithm using execution-speedup rewards on all 250 KernelBench CUDA tasks on A100, reporting $3.12\times$ mean ($1.42\times$ median) speedup over KernelBench default baselines and $2.77\times$ over `torch.compile`. Shows RL discovers compound CUDA optimizations and rejects counterproductive transformations from reward signals alone.
- **Bearing on AKOL:** Demonstrates the upper bound of RL-specialized CUDA optimization, while subsequent audits (KernelBench-Verified, SOL-ExecBench) warn that raw speedup RL rewards without strict anti-cheat and realistic baselines can inflate gains.

#### 29. CUDA-L2: Surpassing cuBLAS Performance for Matrix Multiplication through Reinforcement Learning
- **Authors:** Songqiao Su, Xiaoya Li, Albert Wang, Guoyin Wang, Jiwei Li, Chris Shum
- **Year:** 2025
- **Venue / ID:** arXiv:2512.02551
- **URL:** https://arxiv.org/abs/2512.02551
- **Summary:** Applies LLM + RL directly to Half-precision GEMM (HGEMM) CUDA kernels across 1,000 matrix configurations, outperforming `torch.matmul` (+22.0%), cuBLAS (+19.2%), and cuBLASLt-AutoTuning (+11.4% offline, +15.9% server mode). Proves automated search can surpass closed-source vendor libraries on heavily tuned textbook GEMM shapes.
- **Bearing on AKOL:** Underscores why AKOL's twin-pair design (textbook kernel vs. authored novel twin) is essential: textbook GEMM is heavily represented in pretraining/tuning literature and saturable by search, whereas novel twins test genuine reasoning under abstraction constraints.

#### 30. Kevin: Multi-Turn RL for Generating CUDA Kernels
- **Authors:** Carlo Baronio, Pietro Marsella, Ben Pan, Simon Guo, Silas Alberti (Stanford / Cognition AI)
- **Year:** 2025
- **Venue / ID:** arXiv:2507.11948
- **URL:** https://arxiv.org/abs/2507.11948
- **Summary:** Develops a multi-turn RL training recipe with turn-level credit assignment on top of QwQ-32B for iterative CUDA kernel generation, lifting pure-CUDA correctness from 56% to 82% and mean speedup from $0.53\times$ to $1.10\times$ (beating o4-mini's $0.78\times$). Crucially finds that scaling serial refinement turns outperforms parallel sampling for iterative kernel optimization.
- **Bearing on AKOL:** Directly supports AKOL's live single-session iterative agent design (serial refinement beats parallel sampling) and demonstrates that an open-weight 32B model can compete with proprietary reasoning models when given proper feedback—highlighting the value of testing open-weight models in AKOL.

#### 31. Dr. Kernel: Reinforcement Learning Done Right for Triton Kernel Generations
- **Authors:** Wei Liu, Jiawei Xu, Yingru Li, Longtao Zheng, Tianjian Li, Qian Liu, Junxian He
- **Year:** 2026
- **Venue / ID:** arXiv:2602.05885
- **URL:** https://arxiv.org/abs/2602.05885
- **Summary:** Builds `KernelGYM` (a distributed GPU RL environment with built-in reward-hacking checks) and introduces Turn-level Reinforce-Leave-One-Out (TRLOO) plus Profiling-based Rewards and Rejection Sampling to counter biased GRPO gradients and lazy optimization in Triton RL. Trains `Dr. Kernel-14B`, achieving $\ge 1.2\times$ speedup on 31.6% of KernelBench L2 tasks (47.8% best-across-turns), surpassing Claude-4.5-Sonnet (26.7%) and GPT-5 (28.6%).
- **Bearing on AKOL:** Provides strong evidence that small open-weight models can reach frontier performance in Triton's higher-level abstraction while documenting "lazy optimization" (stopping at trivial correctness)—a key behavioral pattern for AKOL's trajectory coding.

#### 32. AutoTriton: Automatic Triton Programming with Reinforcement Learning in LLMs
- **Authors:** Shangzhan Li, Zefan Wang, Ye He, Yuxuan Li, Qi Shi, Jianling Li, Yonggang Hu, Wanxiang Che, Xu Han, Zhiyuan Liu, Maosong Sun (Tsinghua University)
- **Year:** 2025
- **Venue / ID:** arXiv:2507.05687
- **URL:** https://arxiv.org/abs/2507.05687
- **Summary:** Combines supervised fine-tuning with GRPO reinforcement learning using rule-based and execution-based rewards to train an 8B Triton-specialized LLM. Evaluated across TritonBench and KernelBench, AutoTriton-8B matches mainstream large frontier models (Claude-4-Sonnet, DeepSeek-R1-0528) on Triton generation.
- **Bearing on AKOL:** Reinforces the capability $\times$ abstraction asymmetry: Triton's concise Python-like DSL enables even 8B open-weight models to become competitive once exposed to execution feedback, whereas low-level CUDA remains far steeper for small models.

---

### 3.4 General-Purpose & Repository-Level Code Performance Benchmarks

#### 33. SWE-Perf: Can Language Models Optimize Code Performance on Real-World Repositories?
- **Authors:** Xinyi He, Qian Liu, Mingzhe Du, Lin Yan, Zhijie Fan, Yiming Huang, Yin Zheng, Zejian Yuan, Zejun Ma
- **Year:** 2025
- **Venue / ID:** ICML 2026 / arXiv:2507.12415
- **URL:** https://arxiv.org/abs/2507.12415
- **Summary:** Curates 140 repository-level Python performance-optimization tasks from real GitHub PRs with performance tests and expert patches, evaluating file-level (Agentless) and repo-level (OpenHands) agents. Reveals a large gap between current LLM agents and human expert optimizations in realistic multi-file codebases.
- **Bearing on AKOL:** Contextualizes AKOL within the broader 2025–2026 shift from correctness benchmarks to agentic performance benchmarks, while showing why isolated GPU kernels require hardware-grounded SOL bounds rather than PR-patch comparisons alone.

#### 34. SWE-fficiency: Can Language Models Optimize Real-World Repositories on Real Workloads?
- **Authors:** Jeffrey Jian Ma, Milad Hashemi, Amir Yazdanbakhsh, Kevin Swersky, Ofir Press, Enhui Li, Vijay Janapa Reddi, Parthasarathy Ranganathan (Harvard / Google DeepMind / Princeton)
- **Year:** 2025
- **Venue / ID:** ICML 2026 / arXiv:2511.06090
- **URL:** https://arxiv.org/abs/2511.06090
- **Summary:** Introduces 498 repository-level performance tasks across 9 scientific/ML Python libraries (`numpy`, `pandas`, `scipy`, etc.) where agents must localize bottlenecks from slow workloads and match human PR speedups while preserving unit tests. Frontier agents achieve $<0.23\times$ of expert speedup on average, failing at cross-function bottleneck localization and correctness preservation.
- **Bearing on AKOL:** Reinforces the "correctness vs. performance engineering" chasm on scientific workloads and provides a benchmark-design precedent for measuring fraction of achievable optimization gain rather than binary pass/fail.

#### 35. GSO: Challenging Software Optimization Tasks for Evaluating SWE-Agents
- **Authors:** Manish Shetty, Naman Jain, Jinjian Liu, Vijay Kethanaboyina, Koushik Sen, Ion Stoica (UC Berkeley)
- **Year:** 2025
- **Venue / ID:** NeurIPS 2025 / arXiv:2505.23671
- **URL:** https://arxiv.org/abs/2505.23671
- **Summary:** Automatically extracts 102 difficult optimization tasks across 10 multi-language codebases from commit histories with performance tests as specifications, benchmarking SWE-agents against expert commits. Leading agents achieve <5% success even with inference-time scaling, with qualitative trajectory analysis identifying struggles with low-level languages and "lazy optimization" strategies.
- **Bearing on AKOL:** Directly flags "difficulties with low-level languages" and "lazy optimization" as dominant agentic failure modes across general systems code, motivating AKOL's controlled comparison across abstraction levels and trajectory-level decision coding.

#### 36. Learning Performance-Improving Code Edits (PIE)
- **Authors:** Alexander Shypula, Aman Madaan, Yimeng Zeng, Uri Alon, Jacob Gardner, Milad Hashemi, Graham Neubig, Parthasarathy Ranganathan, Osbert Bastani, Amir Yazdanbakhsh (UPenn / CMU / Google DeepMind)
- **Year:** 2023 (ICLR 2024)
- **Venue / ID:** ICLR 2024 Spotlight / arXiv:2302.07867
- **URL:** https://arxiv.org/abs/2302.07867
- **Summary:** Curates >77,000 slow-to-fast C++ competitive programming submission pairs and evaluates LLM code optimization deterministically inside the `gem5` full-system simulator to eliminate commodity hardware measurement noise. Prompting and performance-conditioned fine-tuning achieve $6.86\times$ mean speedup (best-of-8) versus $3.66\times$ for average human programmers.
- **Bearing on AKOL:** Foundational benchmark establishing disciplined, low-noise execution timing for LLM code optimization and demonstrating that starting from naive slow code (as in AKOL) yields clean, measurable optimization trajectories.

---

### 3.5 GPU Programming Abstractions & Roofline Vocabulary Classics

#### 37. Effective Extensible Programming: Unleashing Julia on GPUs (`CUDA.jl` / `CUDAnative.jl`)
- **Authors:** Tim Besard, Christophe Foket, Bjorn De Sutter (Ghent University)
- **Year:** 2019 (arXiv Dec 2017)
- **Venue / ID:** IEEE TPDS 2019 / arXiv:1712.03112
- **URL:** https://arxiv.org/abs/1712.03112
- **Summary:** Introduces the compiler architecture (`CUDAnative.jl`, precursor to `CUDA.jl`) that lowers high-level dynamic Julia code through LLVM directly to NVIDIA PTX while reusing host compiler infrastructure and metaprogramming. Demonstrates productivity gains alongside kernel performance matching native NVIDIA CUDA C++ on Rodinia benchmarks.
- **Bearing on AKOL:** Defines the exact technical foundation of AKOL's middle-tier language (`CUDA.jl`): proves that Julia can match CUDA C++'s hardware ceiling (so any agent gap on AKOL reflects abstraction/ecosystem/toolchain interactions, not an inherent Julia speed limit).

#### 38. TileLang: A Composable Tiled Programming Model for AI Systems *(plus foundational vocabulary anchors Tillet et al. 2019 & Williams et al. 2009)*
- **Authors:** Lei Wang, Yu Cheng, Yining Shi, Zhengju Tang, Zhiwen Mo, Wenhao Xie, Lingxiao Ma, Yuqing Xia, Jilong Xue, Fan Yang, Zhi Yang (Microsoft Research / Peking University)
- **Year:** 2025
- **Venue / ID:** arXiv:2504.17577
- **URL:** https://arxiv.org/abs/2504.17577
- **Summary:** Introduces TileLang, a Pythonic tiled GPU programming model that explicitly decouples tensor dataflow from scheduling primitives (thread binding, memory layout, tensorization, software pipelining) with automatic layout inference across NVIDIA and AMD GPUs, matching or exceeding hand-tuned libraries in concise code.
- **Bearing on AKOL:** Directly maps the intermediate abstraction spectrum between Triton (fully hidden thread/layout decisions) and CUDA C++ (fully user-managed), helping formalize AKOL's AUTO/USER/HIDDEN decision control map.

*(Note: Three additional foundational vocabulary papers were also opened and verified to anchor AKOL's terminology: **Philippe Tillet, H. T. Kung, David Cox**, "Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations," ACM MAPL 2019, https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf [defines block/tile-level GPU abstraction where coalescing, shared-memory layout, and synchronization are compiler-managed AUTO decisions]; **Benjamin F. Spector, Simran Arora, Aaryan Singhal, Daniel Y. Fu, Christopher Ré**, "ThunderKittens: Simple, Fast, and Adorable AI Kernels," 2024, arXiv:2410.20399, https://arxiv.org/abs/2410.20399 [defines warp/block/grid tile abstractions embedded in CUDA]; and **Samuel Williams, Andrew Waterman, David Patterson**, "Roofline: An Insightful Visual Performance Model for Multicore Architectures," CACM 2009 / UCB Tech Report EECS-2008-134, https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html [defines the operational-intensity roofline and fraction-of-speed-of-light vocabulary].)*

---

## Part 4: Top 8 Most Relevant Papers for AKOL

1. **$\mu$CUTLASS — Hari et al. (2026, arXiv:2603.29010):** The single closest study to AKOL's thesis. Directly asks "what is the ideal abstraction level for an LLM-driven GPU kernel optimization agent?", demonstrates a strong model-capability $\times$ abstraction interaction (largest gains on weakest model), uses SOL bounds and attempt/cost curves, and quantifies $1.9\times$ gaming inflation—making it the primary benchmark AKOL must differentiate from (general GPU languages CUDA/Julia/Triton vs. library-wrapping DSL; open-weight models; explicit AUTO/USER/HIDDEN control map; twin pairs).
2. **Klepl, Brabec, Kruliš (2026, arXiv:2608.08085):** The essential empirical foil for AKOL's C3. Demonstrates on PolyBench (CPU) that higher-level scheduling DSLs (Halide, Exo, Noarr) can *underperform* direct C in both speedup and validity, and wrestles directly with C2 (baseline parity across languages via closest-to-C translation selection).
3. **SOL-ExecBench — Lin et al. (2026, arXiv:2603.19173):** The methodological gold standard for AKOL's C2 and evaluation harness. Proves mathematically and empirically ($r=0.10$ log–log) that speedup over software baselines fails to predict proximity to hardware limits, formalizes analytical Speed-of-Light bounds (SOLAR/Orojenesis), and establishes the anti-reward-hacking sandbox blueprint (clock locking, 256 MB L2 flush, pointer shifting, subprocess isolation).
4. **FlashInfer-Bench — Xing et al. (2026, arXiv:2601.00227):** The closest head-to-head CUDA vs. Triton agent comparison on identical GPU hardware (B200). Directly exposes AKOL's C1 mechanism in action: Triton beats CUDA by $4.5\times$ on GPT-5 GEMM largely because Triton's compiler automatically targets Blackwell `tcgen05` and software pipelining while CUDA agents default to obsolete `wmma` or cheat via cuBLAS calls.
5. **Bantel et al. (2026, arXiv:2606.16534):** The closest Julia + live terminal agent + proprietary-vs-open-weight HPC study. Reveals that agents *resist* higher-level runtime abstractions (`Dagger.jl`) by reintroducing manual control unless constrained, shows open-weight Qwen3-Coder-Next collapsing at scale while commercial models succeed, and explicitly flags the lack of a non-Julia/hardware ground truth as its main limitation—which AKOL directly resolves.
6. **KernelBench-Verified — Zhang et al. (2026, arXiv:2607.16241):** Crucial methodological warning for AKOL's C2 and hidden-judge design. Shows how an unoptimized baseline flag (missing TF32) and narrow input distributions invert frontier conclusions ($1.43\times \to 0.88\times$), and warns that multi-turn feedback can leak hidden tests unless judge APIs remain strictly opaque.
7. **Atrex-Bench — Yang et al. (2026, arXiv:2607.14541):** Closest sibling to AKOL's hidden-judge + fraction-of-roofline + unfamiliar-DSL protocol. Uses an out-of-distribution DSL (FlyDSL) to test in-context learning rather than recall, and introduces target-DSL device-time share to detect the "correctness illusion" (passing via PyTorch/vendor fallbacks)—a guard AKOL must enforce in Julia (`CUDA.jl` vs. `CUBLAS`) and Triton/CUDA.
8. **KernelBenchX — Wang et al. (2026, arXiv:2605.04956)** *(tied closely with **Cheng et al. 2026, arXiv:2607.26083**)*: Provides the strongest precedent for trajectory/diff coding (352 GEAK diffs exposing repair-biased iteration where speedup drops as compile rate rises) and variance attribution (task structure beats method identity $3\times$), while Cheng et al. (2026) demonstrates the exact C2 cross-language baseline pitfall across C++, Julia, and Python CLRS agents.

---

## Part 5: Gaps — What Nobody Seems to Have Done

Across all 38 verified papers (including 2025–2026 frontier work), **seven specific methodological and empirical gaps** remain completely open—mapping directly onto AKOL's C1, C2, C3 and its seven planned contributions:

1. **No formal AUTO / USER / HIDDEN decision control map across GPU programming languages (AKOL C1):**
   Prior work observes qualitatively that Triton auto-lowers `tl.dot()` to `tcgen05` (FlashInfer-Bench), that $\mu$CUTLASS hides CUTLASS template plumbing, or that `Dagger.jl` delegates scheduling (Bantel et al.). *Nobody* has constructed an explicit, cross-language control map classifying every GPU performance lever (coalescing, shared-memory staging, bank-conflict padding, warp/tile scheduling, vectorization, Tensor Core lowering, register pressure, async pipelining, autotuning) into `AUTO` (compiler-handled), `USER` (agent-controllable), or `HIDDEN` (inaccessible/opaque) across CUDA C++, Julia `CUDA.jl`, and Triton—making prior "language X beats language Y" claims non-objective because compiler labor and agent labor are confounded.

2. **No equalized naive-kernel starting baselines + shared hardware SOL reference across three general GPU languages on the same GPU (AKOL C2):**
   Every existing cross-language study breaks C2 in one of three ways: (a) comparing speedups against unequal per-language baselines (Cheng et al. 2026: 29 ms Python vs. 0.02 ms Julia serial baselines), (b) comparing against a single PyTorch/library baseline where one language inherits vendor kernels or compiler autotuning (FlashInfer-Bench, $\mu$CUTLASS), or (c) confounding language with different hardware chips (MultiKernelBench: CUDA/L20 vs. AscendC/910B2 vs. Pallas/TPU; ModelBlaster: CUDA/L40S vs. OpenCL/Adreno vs. RVV/Saturn). Nobody has started agents from *algorithmically isomorphic naive GPU kernels* in CUDA C++, Julia `CUDA.jl`, and Triton on the **exact same GPU** and scored both within-language speedup and **shared physical fraction-of-SOL** (separating starting-baseline advantage from agentic optimization lift and absolute hardware proximity).

3. **No matched "twin task pairs" (textbook kernel vs. authored novel twin) to separate memorization from optimization reasoning:**
   ParEval used small variations (e.g., reverse prefix sum), ParEval-Repo included one publicly ported app (`XSBench`) alongside custom `nanoXOR`, and Atrex-Bench chose an unseen DSL (FlyDSL). *Nobody* has built **structurally matched twin pairs**—pairing a canonical textbook GPU kernel (e.g., standard stencil/reduction/attention/matmul) with an authored, unseen novel twin possessing matched arithmetic intensity, memory footprint, and SOL regime—to measure the *within-pair memorization premium* and test whether higher-level abstractions cushion the drop on novel kernels.

4. **No systematic decision-level coding of live-session agent trajectories across languages:**
   KernelBenchX coded 352 diffs in a single Triton loop (GEAK) into coarse repair categories, ModelBlaster logged coarse action labels in CUDA, and Bantel et al. qualitatively summarized Julia logs. *Nobody* has coded full live-session bash/edit/profile trajectories at the **performance-decision level** across languages—testing *which* `USER` levers agents actually pull, when they stall in repair loops, when they fight runtime abstractions (as Bantel et al. noticed anecdotally), and whether optimization order differs by language and model tier.

5. **No randomized disclosure of toolchain / compiler decisions:**
   Several papers toggle hardware specs (KernelBench §5.2.2), delayed NCU profiling (CuTeGen), optimization hints/plans (Klepl et al.), or anti-cheat prompt clauses ($\mu$CUTLASS Table 4). *Nobody* has run a **randomized disclosure experiment** revealing vs. withholding what the compiler/toolchain handles automatically (`AUTO`) vs. leaves exposed (`USER`), directly testing whether agents waste turns trying to manually re-implement compiler-managed optimizations (or conversely fail to exploit compiler-exposed knobs) due to mental-model mismatch.

6. **No controlled Capability $\times$ Abstraction interaction study on GPUs including open-weight models and Julia `CUDA.jl`:**
   $\mu$CUTLASS showed a strong capability $\times$ DSL interaction across GPT-5-mini/5/5.2 (proprietary only, CUTLASS DSL only); FlashInfer-Bench compared CUDA vs. Triton on proprietary models only; Bantel et al. included open-weight Qwen3-Coder-Next in Julia but on CPUs only; and zero LLM-agent benchmarks evaluate **Julia `CUDA.jl`** on GPUs against CUDA C++ and Triton. Whether open-weight models narrow the gap with proprietary frontier models specifically at intermediate/high GPU abstraction levels (or suffer a low-resource syntax collapse on `CUDA.jl` while thriving on Triton) is completely unmeasured.

7. **No cross-language budget crossover curves (performance vs. tokens / tool calls / wall-clock time):**
   $\mu$CUTLASS plotted `Attempt-Fast-p(2)` for raw CUDA vs. $\mu$CUTLASS, AlgoTune plotted dollar-budget crossovers across models (single Python harness), and Klepl et al. plotted best-of-$k$ ($k=1..5$) across C/Halide/Exo/Noarr (non-agentic CPU). *Nobody* has plotted **live-agent budget crossover curves across GPU programming languages**—answering the core non-obvious question (C3) of whether Triton wins at low budgets (fast convergence via `AUTO` compiler passes) while CUDA C++ or Julia `CUDA.jl` crosses over at higher budgets (higher `USER`-controlled ceiling), and where that crossover shifts between proprietary and open-weight models and between textbook vs. novel twin tasks.
