# Scout Report: Hard GPU Kernels from LLM Inference, Mixed-Precision Numerical Linear Algebra, and Kernel Verification

*Verification note: Every cited paper, repository, lecture, and tool documentation entry below was verified against its live arXiv, HAL, ACM/IEEE/SIAM/USENIX/MLSys/NeurIPS/ICLR, NVIDIA, or GitHub page via search-grounded web retrieval (`search_web`; raw HTML socket fetching is disabled in this sandboxed environment). Any secondary reference whose primary page was not directly retrieved is marked `UNVERIFIED`. No titles, authors, venues, or identifiers are inferred from memory.*

---

## Executive Framing: Why Textbook Kernels Fail to Separate Frontier Coding Agents

Frontier LLM coding agents effortlessly achieve $5\times\text{--}10\times$ speedups over naive PyTorch or scalar C++ baselines on textbook GPU kernels (dense GEMM, standard FlashAttention, row-wise softmax, parallel scan, matrix transpose) because:
1. **Canonical schedules are heavily memorized:** Standard 2D shared-memory tiling, `float4` vectorized loads, warp-shuffle reductions (`__shfl_xor_sync`), and `tl.dot` Triton templates appear thousands of times in pretraining corpora (`NVIDIA/cutlass`, `triton-lang/triton`, `gpu-mode/lectures`).
2. **Data-parallel regularity forgives sloppy scheduling:** When all thread blocks (CTAs) execute identical trip counts over aligned power-of-two tiles with uniform precision, neither load imbalance, cross-CTA synchronization ordering, register-spill cliffs, nor dynamic underflow/rounding drift are exposed.

By contrast, production **LLM inference engines** (`vLLM`, `SGLang`, `FlashInfer`, `TurboMind`, `DeepGEMM`, `Marlin`, `MegaBlocks`) and **mixed-precision numerical linear algebra solvers** (`HiCMA`/`PaRSEC`, `MAGMA`, Ozaki-scheme tensor-core emulators) are dominated by kernels whose **mathematical specification is 20–40 lines of elementary loops**, yet whose hardware-saturating schedule requires solving coupled systems-level constraints:
- **Precision-accuracy-throughput coupling (RQ1):** Sub-byte/low-bit Tensor Cores (`INT8`, `INT4`, `FP8`, `MXFP4`, `NVFP4`) run $2\times\text{--}16\times$ faster than `FP16`/`FP32`/`FP64`, but naive casting violates backward-error bounds via saturation, catastrophic cancellation, or silent subnormal underflow, while naive on-the-fly dequantization starves Tensor Cores on integer/ALU pipes (`LOP3`, `PRMT`, `I2F`).
- **Irregular, skinny, and ragged geometry (RQ2):** Decode batches ($M \in [1, 32]$), Zipf-skewed Mixture-of-Experts (MoE) token counts, and paged variable-length KV caches break static 2D output-tile mapping via wave quantization, SM starvation, uncoalesced gathers, and padding waste.
- **Latent concurrency races and numerical edge cases (RQ3):** The exact techniques required to close the Speed-of-Light (SOL) gap—persistent work-stealing, Stream-K cross-CTA turnstiles, warp-specialized producer-consumer barriers, asynchronous copies (`cp.async` / TMA), and non-associative split-K reductions—introduce data-dependent races and input-specific `NaN`/rounding failures that pass standard Gaussian unit tests.

---

## Hardware Capability Matrix for Benchmark Design

Before cataloging kernels, GPU hardware constraints dictate which mixed-precision fast paths exist natively versus requiring register-level software unpacking:

| Architecture | Example GPUs | Compute Cap. | Native Tensor Core Fast Paths | Key Async / Sync Primitives | Critical Trap for Benchmark Design |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Turing** | T4, RTX 2080 Ti | `sm_75` | `FP16`, `INT8`, **`INT4`** (`mma.sync...s4`), `INT1` | `__syncthreads()`, warp `mma.sync` | No `BF16`, no `cp.async`, no `FP8`; 1:32 `FP64` rate on T4. Cheapest cloud GPU with native `INT8`/`INT4` Tensor Cores. |
| **Ampere** | A100, A10, RTX 3090 | `sm_80` / `sm_86` | `FP64` (A100 only), `TF32`, `BF16`, `FP16`, `INT8`, **`INT4`** (`mma.sync.m16n8k64...s4`), 2:4 sparsity | `cp.async` (GMEM $\to$ SMEM bypass), `cooperative_groups` | Consumer `sm_86` has 1:64 `FP64` throughput and smaller L2/SMEM than A100 (`164 KB` SMEM/SM on `sm_80` vs `100 KB` on `sm_86`). |
| **Ada Lovelace** | L4, L40S, RTX 4090 | `sm_89` | **`FP8` (`E4M3`/`E5M2`)**, `BF16`, `FP16`, `TF32`, `INT8`, **`INT4`** | `cp.async` (warp-level `mma.sync` for `FP8`) | Has `FP8` Tensor Cores, **not** Hopper `wgmma` or TMA; 1:64 `FP64` rate; L4/4090 have large L2 (`48–72 MB`) relative to HBM bandwidth. |
| **Hopper** | H100, H200, GH200 | `sm_90a` | **`FP8` (`E4M3`/`E5M2`)**, `FP64` (H100/GH200), `TF32`, `BF16`, `FP16`, `INT8` (`wgmma.mma_async`) | **TMA** (bulk async tensor copy), **WGMMA** (warpgroup MMA), `mbarrier`, CTA Clusters / DSMEM | **Native hardware `INT4` Tensor Cores were removed on Hopper** (`s4` PTX falls back to software emulation); `W4A16`/`W4A8` must unpack `INT4` in registers to `FP16`/`BF16`/`FP8`/`INT8` before `wgmma`. |
| **Blackwell** | B200, GB200, RTX 5090 | `sm_100a` / `sm_120` | **`NVFP4` (`E2M1`, block-16)**, **`MXFP4` (`E2M1`, block-32)**, `MXFP8`, `FP8`, `BF16`, `FP16`, `INT8` | **`tcgen05`** (`sm_100a`), **Tensor Memory (TMEM)**, 2-CTA MMA, hardware block-scale swizzling | Hardware scales down native `FP64` relative to `FP4` peak, motivating Ozaki-FP4/FP8 and MX-Cholesky; `sm_120` (consumer RTX 5090) differs from `sm_100a` (`tcgen05`/TMEM). |
| **CPU C++ Proxy** | x86-64 (AVX-512 / AMX), ARM64 (NEON / SVE / SME) | Host CPU | `vpdpbusd` (`AVX512_VNNI`), `sdot`/`udot` (NEON), `AMX-INT8`/`BF16` | OpenMP tasks, C++20 `std::atomic` (` memory_order_acq_rel`), SIMD | Reproduces cache-tiling, SIMD nibble unpacking (`pshufb`/`tbl`), ragged work-stealing, false sharing, and acquire-release race bugs without GPU hardware. |

---

## Part 1: Kernel Catalog Across RQ1 and RQ2

### RQ1 Kernels: Precision Assignment and Mixed-Precision Linear Algebra on 8-Bit and 4-Bit Fast Paths

---

#### Kernel 1.1: Weight-Quantized Mixed-Input GEMM (`W4A16`, `W4A8`, `MXFP4` / `NVFP4` Dequant-Fused Contraction)

- **Computation:** Given activation matrix $X \in \mathbb{F}_{16}^{M \times K}$ (or dynamically quantized $\mathbb{I}_8 / \mathbb{F}_8$), bit-packed 4-bit weights $W_q \in \{0,\dots,15\}^{K \times N}$ (packed 8 nibbles per `uint32`), and group-wise scales/zeros $S, Z \in \mathbb{F}_{16}^{(K/G) \times N}$ (or hierarchical 2-level scales), compute $Y = X \cdot \text{dequant}(W_q, S, Z)$.
- **The Obvious Version:** Either (a) launch a standalone dequantization kernel materializing $W_{\text{fp16}} \in \mathbb{F}_{16}^{K \times N}$ in HBM followed by `cublasHgemm`, or (b) write a naive fused CUDA/Triton loop that loads packed `uint32` weights in standard row/column order, extracts nibbles via sequential shifts, converts integers via scalar `int2half` (`I2F`), multiplies scales, and feeds `mma.sync` or `tl.dot`.
- **The Expert Version:**
  - **MARLIN** (Frantar, Castro, Chen, Hoefler, Alistarh, `arXiv:2408.11743`; `IST-DASLab/marlin`): Offline pre-permutes 4-bit weights and group scales into an exact Tensor-Core register-fragment interleaved layout (`[0, 2, 4, 6, 1, 3, 5, 7]` nibble ordering) so 128-bit `ldmatrix` / shared-memory loads land directly in the target lanes without cross-lane shuffles; replaces slow `I2F` instructions with IEEE-754 exponent-bias bit manipulation using a single `LOP3.B32` + `HSUB2` sequence; overlaps HBM $\to$ SMEM `cp.async` stages, SMEM $\to$ RF loads, ALU dequantization, and Tensor Core pipes, paired with a striped persistent CTA scheduler across SMs plus L2-friendly swizzling and two-step split-K reduction.
  - **vLLM Machete** (`vllm-project/vllm`, Neural Magic / Red Hat AI, CUTLASS 3.5.1+): Replaces Ampere warp-level `mma.sync` (which underutilizes Hopper) with Hopper warp-specialized `wgmma.mma_async`, pre-shuffling 4-bit weights so 128-bit SMEM reads feed register upconversion overlapped with warpgroup MMA.
  - **TurboMind / LMDeploy** (Zhang et al., EuroSys, `arXiv:2508.15601`; `InternLM/lmdeploy`): Co-designs offline weight packing and online `cp.async` software-pipelined dequantization across `W4A16`, `W4A8`, and hybrid KV precisions.
  - **QServe** (Lin, Tang, Yang, Han et al., MLSys, `arXiv:2405.04532`): Introduces `W4A8KV4` with **progressive group quantization** (quantizing weights first to `INT8` with per-channel `FP16` scales, then to `INT4` with unsigned per-group `INT4` scales) and register-level compute-aware weight reordering so `INT4` $\to$ `INT8` decompression requires only fast integer bit-ops before `INT8` Tensor Cores, avoiding `FP16` dequant bottlenecks at larger batches.
  - **FLUTE** (Guo, Brandon, Cholakov, Ragan-Kelley, Xing, Kim, Findings of EMNLP, `arXiv:2407.10960`): Restructures non-uniform 3-bit/4-bit lookup-table (LUT) weights offline and duplicates vectorized LUTs across shared-memory banks (`prmt`/vectorized gather) to avoid bank conflicts during register dequantization.
  - **MR-GPTQ & QuTLASS** (Egiazarian, Castro, Kuznedelev et al., `arXiv:2509.23202`): Fuses online block-wise Walsh-Hadamard activation rotations with `MXFP4` (group-32 `E8M0` scales) and `NVFP4` (group-16 `FP8` scales + global `FP32` scale) CUTLASS 4.x / Blackwell `tcgen05` block-scaled Tensor Core kernels (`ScaleSwizzleMode` into TMEM).
- **The Gap:** Two-kernel dequant+GEMM is $3\times\text{--}4\times$ slower at decode/small batches ($M \le 32$) because materializing $W_{\text{fp16}}$ amplifies HBM traffic $4\times$. Naive fused kernels using `I2F` and unshuffled layouts suffer $20\%\text{--}90\%$ dequantization overhead (documented in QServe `arXiv:2405.04532` and MARLIN `arXiv:2408.11743`), stalling at $25\%\text{--}40\%$ of HBM/Tensor-Core SOL where MARLIN/Machete/QServe sustain $>80\%\text{--}90\%$ up to $M=32\text{--}64$ ($2.5\times\text{--}3.8\times$ kernel gap over naive fused).
- **The Binding Limit:** At $M \le 16$, HBM read bandwidth and L2 sector utilization; at $M \in [32, 256]$, **SIMT ALU/integer instruction issue throughput (`LOP3`/`PRMT`/`FMA`) racing against Tensor Core MMA issue rate** plus SMEM bank conflicts on group scales and register pressure (holding multi-stage `cp.async` fragments + dequantized buffers).
- **Recallable by Name?** **High** for standard `GPTQ`/`AWQ` power-of-two group-128 `W4A16` (MARLIN and Triton `W4A16` tutorials are widely memorized, e.g., GPU MODE Lecture 7). **Low** if weight bit-widths, group sizes (e.g., $G=48$), progressive 2-level scales, or online rotation + outlier bypass break the memorized `[0,2,4,6,1,3,5,7]` nibble pack and shift-by-7 index math.

---

#### Kernel 1.2: Block-Scaled `FP8` GEMM with Fine-Grained Two-Level Accumulation

- **Computation:** Given block-quantized activations $X \in \mathbb{F}_8^{M \times K}$ with per-$1 \times 128$ scales $s_X \in \mathbb{F}_{32}^{M \times (K/128)}$ and weights $W \in \mathbb{F}_8^{K \times N}$ with per-$128 \times 128$ tile scales $s_W \in \mathbb{F}_{32}^{(K/128) \times (N/128)}$, compute $Y_{ij} = \sum_{b=0}^{K/128 - 1} s_{X}(i, b) s_{W}(b, \lfloor j/128 \rfloor) \sum_{k=128b}^{128b+127} X_{ik} W_{kj}$.
- **The Obvious Version:** Per-tensor scaled `cublasLtMatmul` in `FP8` (which loses accuracy under activation outliers), or a Triton loop calling `tl.dot` per $128$-step block and multiplying scales in Python-level tile loops without warp specialization.
- **The Expert Version:**
  - **DeepGEMM** (`deepseek-ai/DeepGEMM`): Hopper-specific lightweight JIT C++ kernel using TMA bulk loads, warp-specialized producer/consumer warpgroups (`mbarrier`), and **two-level accumulation (CUDA-core promotion)**: because Hopper `FP8` `wgmma` internal accumulators have limited mantissa bits (~13-bit effective precision before rounding), `wgmma` accumulates for one $K=128$ micro-block into `wgmma` registers, then promotes and scales `accum_fp32 += wgmma_reg * (s_X * s_W)` on SIMT CUDA cores concurrently with the next TMA/WGMMA stage, alongside non-power-of-two SMEM padding/swizzling and unaligned TMA multicast.
  - **FlashAttention-3** (Shah, Bikshandi, Zhang, Thakkar, Ramani, Dao, NeurIPS 2024, `arXiv:2407.08608`; GPU MODE Lecture 36): Overlaps asynchronous `wgmma` and softmax/rescaling via ping-pong warpgroup scheduling and applies block quantization + incoherent Hadamard processing to bound `FP8` outlier error.
- **The Gap:** Naive Triton block-scaled `FP8` loses $1.7\times\text{--}2.7\times$ on Hopper because serializing `wgmma.wait_group` before every CUDA-core scale promotion drains the Tensor Core pipeline; omitting CUDA-core promotion violates FP32 reference accuracy due to Hopper's reduced-precision internal `FP8` accumulator.
- **The Binding Limit:** Overlapping WGMMA Tensor Core pipeline occupancy with SIMT `FFMA` promotion throughput under a strict **255-register-per-thread ceiling** (warpgroup register reallocation via `setmaxnreg.inc` / `setmaxnreg.dec`) and TMA `mbarrier` synchronization latency.
- **Recallable by Name?** **Medium-High** since `deepseek-ai/DeepGEMM` (early 2025) open-sourced clean ~300-line Hopper kernels. Easily defeated by coupling fine-grained scaling with irregular data-dependent block skipping or non-uniform precision slices.

---

#### Kernel 1.3: Ozaki-Scheme High-Precision Emulation on `INT8` / `FP8` / `FP4` Tensor Cores

- **Computation:** Given high-precision matrices $A \in \mathbb{F}_{64}^{M \times K}, B \in \mathbb{F}_{64}^{K \times N}$ (or $\mathbb{F}_{32}$) and target accuracy $\tau$, split each mantissa relative to row/column max exponents into $S$ low-bit error-free limbs $A \approx \sum_{p=0}^{S-1} 2^{e_A - b \cdot p} \tilde{A}^{(p)}$ (Scheme I) or residue moduli $m_1, \dots, m_S$ via the Chinese Remainder Theorem (Scheme II), execute low-bit Tensor Core contractions $\tilde{C}^{(p,q)} = \tilde{A}^{(p)} \tilde{B}^{(q)}$ for $p + q \le S - 1$, and reconstruct $C \in \mathbb{F}_{64}^{M \times N}$.
- **The Obvious Version:** Host-orchestrated multi-kernel pipeline: run a splitting kernel to materialize $S$ copies of $\tilde{A}^{(p)} \in \mathbb{I}_8^{M \times K}$ and $\tilde{B}^{(q)} \in \mathbb{I}_8^{K \times N}$ in HBM, invoke `cublasGemmEx` (`CUDA_R_8I` $\to$ `CUDA_R_32I`) $S(S+1)/2$ times, and accumulate into `FP64` in HBM after each call.
- **The Expert Version:**
  - **Ootomo, Ozaki, Yokota (`arXiv:2306.11975`)**: *DGEMM on Integer Matrix Multiplication Unit* — maps mantissa slices onto `INT8` Tensor Cores (`IMMA` accumulating exact integers up to $2^{31}-1$ in `INT32`), carefully sizing bit-width per slice ($b = 7 - \lceil \log_2 K \rceil / 2$) so `INT32` never overflows, outperforming native `FP64` on GPUs with throttled `FP64` units and even rivaling A100 `DGEMM` at moderate slice counts.
  - **Ozaki, Uchino, Imamura (`arXiv:2504.08009`)**: *Ozaki Scheme II* — replaces triangular mantissa-pair products ($S(S+1)/2$ GEMMs) with co-prime integer modular residues requiring only **$S$ independent `INT8` GEMMs** reconstructed via CRT, cutting GEMM count from quadratic to linear in $S$.
  - **Mukunoki (`arXiv:2508.00441`)**: *DGEMM without FP64 Arithmetic* — adapts Ozaki emulation to **`FP8` Tensor Cores** (Addressing Hopper/AI accelerators that dropped fast integer paths or lack `FP64` hardware) combined with pure integer-emulated `FP64` epilogues so zero native `FP64` instructions are needed.
  - **Hayashi, Mukunoki, Hoshino, Katagiri (`arXiv:2608.06812`)**: *DGEMM with Ozaki Scheme I/II on FP4 Tensor Cores: A Base-13 E2M1 Limb Representation* — exploits the fact that doubled `E2M1` (`FP4`) values represent exact small integers, splitting operands into **base-13 limbs** so `FP4` Tensor Core products accumulate error-free inside `FP32` accumulators on Blackwell (`sm_120`/`sm_100`).
- **The Gap:** Naive multi-kernel HBM materialization reads/writes $S$ matrices and $S(S+1)/2$ `INT32`/`FP64` accumulators to HBM, losing $2.5\times\text{--}5\times$ to HBM traffic and `FP64` SIMT epilogue stalls on consumer/AI GPUs (where `FP64` SIMT is 1:64 of `FP32`). Furthermore, static worst-case $S$ wastes $2\times\text{--}4\times$ Tensor Core ops on well-scaled tiles that needed half as many limbs.
- **The Binding Limit:** Trade-off between **slice bit-width vs `INT32`/`FP32` accumulator exactness ceiling** ($\sum_{k=1}^K a_k b_k < 2^{24}$ for exact `FP32` integer representation, $< 2^{31}$ for `INT32`), HBM bandwidth amplification from multi-slice storage, and low-throughput `FP64` accumulation in the reconstruction epilogue.
- **Recallable by Name?** **Low-to-Medium.** While the classical Ozaki splitting formula is known in HPC literature, fusing online mantissa/CRT slicing, L2/SMEM slice reuse, exact `FP32`/`INT32` overflow-free blocking, and **per-tile adaptive limb pruning** into a single GPU kernel has almost zero footprint in LLM training corpora.

---

#### Kernel 1.4: Adaptive Per-Tile Mixed-Precision & Tile Low-Rank (TLR) Cholesky Factorization (`POTRF` + `TRSM` + `SYRK` / `GEMM`)

- **Computation:** Factorize symmetric positive-definite $A \in \mathbb{R}^{N \times N}$ tiled into $B \times B$ blocks ($A = L L^T$) such that backward error $\|A - \hat{L}\hat{L}^T\|_F / \|A\|_F \le \varepsilon$, assigning each off-diagonal tile $(i, j)$ or rank-$r_{ij}$ compressed tile $U_{ij} V_{ij}^T$ to the lowest precision in a hardware ladder (e.g., `{FP64, FP32, FP16, FP8/MXFP8, MXFP4}`) permitted by local tile norms.
- **The Obvious Version:** Uniform high-precision `cusolverDnDpotrf` / `cusolverDnSpotrf`, or a naive blocked loop launching separate host-synchronized cuBLAS `TRSM`, `SYRK`, and `GEMM` calls per panel $k = 1 \dots N_b$ with static precision casting that materializes cast copies in HBM.
- **The Expert Version:**
  - **MAGMA Mixed-Precision Iterative Refinement** (Haidar, Tomov, Dongarra, Higham, SC18; Blanchard, Higham, Lopez, Mary, Pranesh, *SIAM J. Sci. Comput.* 2020, `DOI: 10.1137/19M1289546`): Runs panel `POTRF`/`TRSM` in higher precision while offloading trailing `GEMM` updates to `FP16` Tensor Cores with `FP32` block-FMA accumulation (`TC32`), recovering full `FP64` accuracy via GMRES-IR ($4\times$ speedup over `DPOTRF`).
  - **KAUST ECRC `HiCMA` / `HiCMA-X` & `PaRSEC` Adaptive Mixed-Precision / TLR Cholesky**:
    - Akbudak, Ltaief, Mikhalev, Keyes (*ISC High Performance*; `ecrc/hicma`, `ecrc/hcore`): Compresses off-diagonal tiles as Tile Low-Rank $U_{ij} V_{ij}^T$ with variable ranks $r_{ij}$, facing severe DAG load imbalance resolved via dynamic runtime scheduling.
    - Abdulah, Cao, Pei, Bosilca, Dongarra, Genton, Keyes, Ltaief, Sun (*IEEE TPDS* 2021) & Cao et al. (*SC22*, Gordon Bell Finalist): Combines tile-centric `FP64`/`FP32`/`FP16` precision tiers with TLR compression inside **PaRSEC** asynchronous DAG scheduling (up to $12\times$ speedup over dense `FP64`).
    - Ren, Ltaief, Abdulah, Keyes (`arXiv:2410.09819`): Four-precision (`FP64`/`FP32`/`FP16`/`FP8`) left-looking Cholesky on Grace Hopper GH200 with deterministic static task scheduling to maximize panel reuse and cut bytes-per-word movement ($~3\times$ over `FP64`).
    - **Cao, Mary, Alomairy, Ltaief, Keyes (`hal-05793453`, 2026)**: *Right Precision, Right Place* — replaces static distance-based rules with **online error-controlled precision adaptation** as Schur-complement tile norms evolve during elimination, achieving $+70\%$ over static mixed-precision and $>3.2\times$ over `FP64` on GH200.
    - **Abdurakhmanov, Mary, Ltaief, Keyes, Fahmy (`hal-05641535`, 2026)**: Extends tile-centric Cholesky to **`MXFP8`/`MXFP4`** on NVIDIA GB200 ($1.79\times$ speedup over IEEE mixed-precision, $30\%$ memory reduction), proving that standard tile-norm heuristics fail at 4-bit/8-bit because **underflow** dominates rounding, and introducing an **error-controlled precision ladder** that bounds both rounding and underflow per tile.
- **The Gap:** Sequential panel-by-panel host launches leave $>60\%$ of SMs idle on narrow panels and critical-path `POTRF`/`TRSM` wavefronts; uniform `FP64`/`FP32` misses $3\times\text{--}12\times$ Tensor Core throughput and $2\times\text{--}8\times$ HBM bandwidth savings; naive low-bit casting without an underflow-aware ladder silently loses positive-definiteness (`NaN` in $\sqrt{L_{kk}}$) or misses $\varepsilon$ by orders of magnitude.
- **The Binding Limit:** Critical-path DAG latency (`POTRF` $\to$ `TRSM` lookahead wavefront), heterogeneous tile work imbalance across precisions/ranks, on-the-fly multi-precision format conversion overhead, and HBM panel read bandwidth in left-looking updates.
- **Recallable by Name?** **Very Low** as a self-contained single-GPU persistent kernel. `HiCMA-X` and `PaRSEC` rely on complex multi-thousand-line distributed PTG/JDF runtimes, and the 2026 online rounding+underflow MX ladder (`hal-05641535`, `hal-05793453`) is virtually unmemorized by models.

---

### RQ2 Kernels: Irregular Tiling and Scheduling for LLM Decoding and MoE Routing

---

#### Kernel 2.1: Grouped GEMM with Skewed Expert Token Counts (Dropless MoE Contraction)

- **Computation:** Given $E$ expert weight matrices $W_e \in \mathbb{F}^{K \times N}$ ($e = 0 \dots E-1$) and routed permuted activations $X_e \in \mathbb{F}^{M_e \times K}$ where $\sum_{e=0}^{E-1} M_e = T \cdot k$ and $M_e$ follows a heavy-tailed distribution (e.g., $M_{e_0} = 1800$, dozens of $M_e \in [1, 7]$, many $M_e = 0$), compute $Y_e = X_e W_e$ for all active experts without dropping tokens.
- **The Obvious Version:** Either (a) host-side Python `for e in range(E): if M_e > 0: Y[e] = X[e] @ W[e]` (incurring $E$ kernel launches and host syncs for `M_e`), (b) pad every expert to $\max_e M_e$ for `cublasGemmBatchedEx`, or (c) pad each expert to `BLOCK_M = 128` via `moe_align_block_size` and launch a static 2D grid.
- **The Expert Version:**
  - **MegaBlocks** (Gale, Narayanan, Young, Zaharia, MLSys 2023, `arXiv:2211.15841`): Reformulates dropless MoE (`dMoE`) as **block-sparse matrix multiplication** with blocked-CSR/COO metadata and hybrid tile sizes to avoid capacity-factor dropping and max-token padding ($2.4\times$ over Megatron-LM, $+40\%$ over Tutel).
  - **CUTLASS `sm90` Persistent Grouped GEMM** (`NVIDIA/cutlass`, `sm90_gemm_tma_warpspecialized_pingpong.hpp`, Example 57): Launches a persistent grid of `num_SMs` CTAs running a device-side `ProblemVisitor` (`next_tile()`) that steps seamlessly across ragged $(M_e, N, K)$ boundaries, dynamically patching per-SM TMA tensor descriptors in shared/global workspace (`tensormap_replace`) as warpgroups transition from one expert to the next while ping-ponging TMA loads and WGMMA compute.
  - **DeepGEMM M-Grouped Contiguous & Masked Layouts** (`deepseek-ai/DeepGEMM`): Separates prefill (`m_grouped_gemm_fp8_fp8_bf16_nt_contiguous`, packing active tokens into aligned M-blocks) from CUDA-Graph decode (`m_grouped_gemm_fp8_fp8_bf16_nt_masked`, taking a device-side `masked_m[E]` tensor with zero CPU sync and dynamically skipping empty tiles inside the persistent scheduler).
  - **vLLM & SGLang `fused_moe`** (`vllm-project/vllm`, `sgl-project/sglang`, `arXiv:2312.07104`) & **ScatterMoE** (Tan, Shen, Panda, Courville, `arXiv:2403.08245`): `ScatterMoE` fuses expert linear projections with scattered gather/scatter indexing (`ParallelLinear`) to eliminate materializing padded intermediate copies when token counts per expert are small.
- **The Gap:** Host-loop GEMM is $5\times\text{--}15\times$ slower at decode due to launch overhead; max-padding wastes $5\times\text{--}20\times$ FLOPs under Zipf skew; even static `BLOCK_M=128` padding wastes $>85\%$ of Tensor Core cycles when 60 experts receive $1\text{--}4$ tokens each, while reading full expert weights $W_e$ for 1-token experts hits an HBM wall unless skinny experts switch to a cache/register-optimized path ($2\times\text{--}6\times$ gap between naive padded Triton MoE and adaptive persistent grouped kernels).
- **The Binding Limit:** Dual-regime bottleneck within a single kernel call: **HBM weight bandwidth** on cold experts ($M_e \le 8$) simultaneously coexisting with **Tensor Core math throughput + TMA descriptor/pipeline transition overhead** on hot experts ($M_e \ge 256$), plus SM tail-wave imbalance.
- **Recallable by Name?** **Medium** for basic Triton `fused_moe` with `moe_align_block_size` (memorized from vLLM). **Low** for Hopper/Ada persistent dynamic schedulers that handle Zipf skew without `BLOCK_M` padding waste or fuse gate+up SwiGLU projections under register pressure.

---

#### Kernel 2.2: Skinny Decode GEMM / GEMV ($M \in [1, 32], \text{Large } N, K$) with Split-K and Stream-K

- **Computation:** Dense or quantized contraction $Y = X W$ where $M \in [1, 32]$ (single-stream or small-batch autoregressive decode) and $N, K \in [4096, 28672]$, or awkward aspect ratios where $\lceil M / T_M \rceil \cdot \lceil N / T_N \rceil$ is not an integer multiple of the GPU's SM count (e.g., 108 SMs on A100, 132 SMs on H100, 114/128 SMs on Ada).
- **The Obvious Version:** Standard data-parallel output-stationary 2D tiled GEMM (`grid = (ceil(N/128), ceil(M/128))`). At $M=4, N=4096$, this launches only **32 CTAs** on a 132-SM H100—leaving **75% of SMs completely idle** while each active CTA streams the entire $K=14336$ loop sequentially. Or a naive `atomicAdd` Split-K that blasts uncoalesced `FP16`/`FP32` global atomics from every warp.
- **The Expert Version:**
  - **Stream-K** (Osama, Merrill, Cecka, Garland, Owens, PPoPP 2023, `arXiv:2301.03598`; integrated in `NVIDIA/cutlass`): Abandons output-tile ownership and partitions the **total aggregate inner-loop MAC iterations** ($\lceil M/T_M \rceil \cdot \lceil N/T_N \rceil \cdot (K/T_K)$) evenly across persistent SMs. SMs straddling an output-tile boundary coordinate via a deterministic turnstile/semaphore workspace in L2/GMEM (using acquire-release flags, not unordered `atomicAdd`), eliminating wave quantization across arbitrary shapes (up to **$14\times$ peak speedup, $6.7\times$ mean speedup** over static tile heuristics with a single tile config).
  - **MARLIN Striped Split-K** (`arXiv:2408.11743`) & **TurboMind** (`arXiv:2508.15601`): Assigns persistent stripes across $(N\text{-tiles}, K\text{-slices})$ tuned to L2 cache lines of $X$, performing conflict-free register-to-L2 turnstile serial reduction by the last arriving slice CTA so no secondary reduction kernel launch is needed.
- **The Gap:** $3\times\text{--}14\times$ on wave-quantized or skinny shapes ($M \le 16$, or 133 output tiles on a 132-SM GPU where wave 2 runs at $0.7\%$ occupancy for 50% of total runtime!).
- **The Binding Limit:** HBM weight read bandwidth at $M \le 8$; **wave quantization (tail effect)** and **cross-CTA turnstile synchronization / L2 atomic bandwidth** at $M \in [8, 128]$.
- **Recallable by Name?** Basic Split-K with a second reduction kernel is **High** recall; single-kernel **Stream-K with deadlock-free acquire-release turnstile reduction** is **Low-to-Medium** recall and notoriously bug-prone for LLMs (agents frequently omit `__threadfence()` / `.acq_rel` or deadlock when CTA scheduling is non-preemptive).

---

#### Kernel 2.3: Variable-Length Flash-Decoding and Paged KV-Cache Attention

- **Computation:** Given query batch $Q \in \mathbb{F}_{16}^{B \times H_q \times D}$ ($H_q$ query heads attending to $H_{kv}$ KV heads via Grouped-Query Attention, $G = H_q / H_{kv} \in [4, 8]$), a page table `block_tables[B, max_pages]` indexing non-contiguous KV cache blocks of size $P \in \{1, 8, 16\}$ in $K_{\text{pool}}, V_{\text{pool}}$, and highly skewed sequence lengths $L_b \in [16, 131072]$, compute exact softmax attention $O_b = \text{softmax}(Q_b K_b^T / \sqrt{D}) V_b$.
- **The Obvious Version:** One CTA per `(batch b, head h)` looping sequentially over all `ceil(L_b / P)` pages of request `b`. Or naive Flash-Decoding with fixed `num_splits` across the whole batch (e.g., splitting a 32-token sequence into 32 1-token splits while a 128k-token sequence still bottlenecks a single SM wave!).
- **The Expert Version:**
  - **vLLM PagedAttention** (Kwon et al., SOSP 2023, `arXiv:2309.06180`): Introduces OS-inspired non-contiguous fixed-size KV blocks (`P=16`) with warp-strided gather and PagedAttention v2 partitioned KV reductions, eliminating KV fragmentation ($2\times\text{--}4\times$ serving throughput).
  - **Flash-Decoding** (Dao, Haziza, Massa, Sizov, Oct 2023): Splits the KV sequence dimension across CTAs using online softmax tracking local `(max m_i, sum l_i, output O_i)` rescaled and merged across splits ($2\times\text{--}8\times$ at long context).
  - **SGLang RadixAttention** (Zheng et al., `arXiv:2312.07104`): Maintains a radix tree of paged (`P=1` or block) shared KV prefixes across multi-turn/branching requests.
  - **FlashInfer** (Ye, Chen, Lai et al., MLSys 2025, `arXiv:2501.01005`; GPU MODE Lecture 41): Separates a lightweight deterministic **plan** phase (computing a balanced work-queue partitioning ragged $L_b$ chunks evenly across fixed CUDAGraph-compatible CTAs) from **execute**; folds all $G = H_q/H_{kv}$ GQA query heads into the $M$-tile of Tensor Core MMA (turning memory-bound vector-matrix dot products into Tensor-Core matrix-matrix multiplies!); and uses **Cascade Attention** (multi-level shared-prefix KV reads cached in SMEM across requests, merged via associative `(m, l, O)` states) to avoid redundant HBM reads of shared system prompts.
  - **LeanAttention** (Sanovar, Bharadwaj, St. Amant, Rühle, Rajmohan, `arXiv:2405.10480`): Proves the online softmax rescaling operator is associative and applies **Stream-K uniform tile partitioning** directly across heterogeneous decode sequence lengths so every SM executes an identical number of KV tiles.
- **The Gap:** Per-request CTA assignment under bimodal sequence lengths ($B-1$ short requests of $L=64$ + 1 long request of $L=128\text{k}$) runs on $H_{kv}$ SMs out of 132—a **$10\times\text{--}16\times$ slowdown**. Furthermore, computing GQA heads with scalar SIMT dot products instead of folding $G$ heads into Tensor Core MMA loses another **$2\times\text{--}3\times$**, and re-reading a shared 8k prefix across 32 requests wastes **$8\times\text{--}20\times$ HBM bandwidth**.
- **The Binding Limit:** HBM random/strided page-gather bandwidth, L2 TLB/sector amplification when page size $P$ is small, Tensor Core underutilization when $G < 16$ unless transposed ($K^T Q^T$), and split-KV reduction kernel launch / HBM partial-buffer traffic at short-to-medium latency targets.
- **Recallable by Name?** Standard contiguous FlashAttention-2 and fixed-split Flash-Decoding are **High** recall. **Ragged Stream-K / Cascade shared-prefix DAG attention over non-power-of-two paged quantized KV caches** is **Low** recall.

---

#### Kernel 2.4: MoE Top-$k$ Gating, Block-Alignment Histogram/Scan, and Token Permutation / Unpermutation

- **Computation:** Given hidden states $X \in \mathbb{F}_{16}^{T \times D}$ and router logits $Z \in \mathbb{F}_{32}^{T \times E}$ ($E \in [64, 256], k \in [2, 8]$): (1) select top-$k$ experts and normalized gating weights $(e_{t,r}, w_{t,r})$ per token (with group-limited top-$k$ or softmax/sigmoid), (2) compute per-expert histograms and exclusive prefix sums to build contiguous destination offsets, (3) permute/expand $X$ ($T \to T \cdot k$ rows, optionally quantizing to `FP8`/`INT8` on the fly), and (4) after expert MLPs, unpermute and compute the weighted reduction $Y_t = \sum_{r=1}^k w_{t,r} \hat{Y}_{\text{perm}[t,r]}$.
- **The Obvious Version:** Chain of 6–8 PyTorch ops: `torch.softmax` $\to$ `torch.topk` $\to$ `torch.argsort` (full $O(Tk \log(Tk))$ radix sort over all token-expert pairs!) $\to$ fancy indexing `X[token_ids]` $\to$ expert GEMMs $\to$ `index_add_` (using unordered global atomics across $k$ experts per token) or materializing `[T, k, D]` in HBM before `sum(dim=1)`.
- **The Expert Version:**
  - **vLLM & SGLang MoE Routing Kernels** (`vllm-project/vllm` `csrc/moe/topk_softmax_kernels.cu`, `moe_align_block_size.py`; `sgl-project/sglang` `sgl-kernel`): Custom warp-level bitonic/ballot `topk_softmax` for $E \le 256$ completely in registers without shared-memory spills; replaces $O(Tk \log(Tk))$ sort with a fast single-CTA or multi-CTA shared-memory parallel histogram + Blelloch prefix scan (`moe_align_block_size`); fuses dynamic per-token `FP8` quantization directly into the `permute` write; and replaces `index_add_` atomics in `unpermute` with a **deterministic gather-reduce** where one warp per original token $t$ loads its $k$ inverse-mapped expert outputs into registers in `FP32`, weights them by $w_{t,r}$, and writes $Y_t$ once coalesced.
  - **ScatterMoE** (`arXiv:2403.08245`): Eliminates standalone HBM `permute` and `unpermute` copies altogether by fusing indirect gather/scatter directly into the Triton GEMM prologue/epilogue.
  - **DeepEP** (`deepseek-ai/DeepEP`): Uses warp-specialized SM/TMA ring buffers and lock-free atomic counters to fuse token dispatch, quantization, NVLink/RDMA routing, and weighted combine at ultra-low decode latency.
- **The Gap:** At small-to-medium token counts ($T \in [16, 1024]$, $E = 256, k = 8$, fine-grained MoE like DeepSeek-V3/Qwen3), PyTorch `topk` + `argsort` + `X[idx]` + `[T, k, D]` unpermute takes **longer than the expert GEMMs themselves** ($4\times\text{--}12\times$ overhead on the routing+permute+unpermute chain due to 7 kernel launches and reading/writing $2 \cdot T \cdot k \cdot D$ extra bytes to HBM).
- **The Binding Limit:** Kernel launch latency and shared-memory atomic contention on expert histograms at small $T$; **HBM read/write amplification ($k\times$ fan-out and $k\times$ fan-in)** and L2 cache thrashing on non-contiguous gathers at large $T$.
- **Recallable by Name?** Individual pieces (`topk`, prefix scan) are **High** recall, but **fusing group-limited routing + capacity-free histogram/scan + quantized gather/scatter into fine-grained low-rank experts without materializing `[T*k, D]` in HBM** is **Low** recall.

---

## Part 2: Checking Agent-Written Kernels for Rare Races and Rounding Errors (RQ3)

When LLM coding agents move beyond naive loops toward expert schedules (persistent work-stealing, `cp.async`/TMA multi-buffering, warp specialization, Split-K/Stream-K, aggressive `FP8`/`INT4`/`FP4` quantization), unit tests on 3–5 random `torch.randn` shapes routinely pass broken kernels. A rigorous benchmark judge must target two orthogonal failure classes:

### 2.1 Concurrency Races and Synchronization Hazards Missed by Random Unit Tests

#### Typical Agent-Introduced Concurrency Bugs
1. **Ragged-Tail Async Copy Hazards (`cp.async` / TMA):** Agents emit `cp.async.wait_group<1>()` inside the main $K$-loop assuming $\ge 2$ iterations, then forget a draining `cp.async.wait_all()` when an irregular MoE expert has $M_e$ or $K$ requiring only 1 tile—reading stale/uninitialized SMEM on `sm_80`+ when L2 hits hide the latency 99% of the time.
2. **Warp-Divergent Barriers on Ragged Tiles:** Writing `if (row < M_expert) { ... __syncthreads(); }` hangs or silently corrupts warp schedules under Volta+ Independent Thread Scheduling (ITS) whenever $M_{\text{expert}}$ is not a multiple of block size.
3. **Weak Memory Ordering in Split-K / Stream-K Turnstiles:** Agents write `*flag = 1;` after writing partial sums to global memory without `__threadfence()` or `cuda::atomic_ref<int, thread_scope_device>::store(1, memory_order_release)`. Because L2 write-combining reorders partial-sum stores past the flag store only under heavy cross-SM L2 congestion, unit tests on small inputs pass 99.9% of runs and silently corrupt 0.1% of tiles under load.
4. **Named-Barrier Phase Inversion in Warp-Specialized Kernels:** Producer warps recycle a named barrier or `mbarrier` phase bit across persistent tiles (`ProblemVisitor`) without waiting for consumer warps to finish reading the final stage of the previous expert tile.

#### Tool Landscape and Concrete Harness Strategy
- **NVIDIA Compute Sanitizer** (CUDA Toolkit official suite: `memcheck`, `racecheck`, `synccheck`, `initcheck`):
  - `racecheck` instruments on-chip `__shared__` memory accesses dynamically to report RAW, WAR, and WAW hazards across warps lacking intervening barriers.
  - `synccheck` catches divergent `__syncthreads()`, illegal `__syncwarp(mask)` masks under ITS, and invalid `mbarrier` arrivals.
  - `initcheck` tracks global-memory byte initialization, catching out-of-tile padding reads in MoE/paged kernels that accidentally multiply `0 * NaN = NaN` in uninitialized scratchpads.
  - *Blind spot:* Dynamic sanitizers only check executed paths on the supplied input, and `racecheck` tracks `__shared__` memory—**it does not detect global-memory cross-CTA Stream-K flag races!**
- **iGUARD** (Kamath & Basu, SOSP 2021; `csl-iisc/iGUARD-SOSP21`): NVBit-based in-GPU binary race detector that explicitly models **global-memory scoped synchronization** (CTA vs device scope), **Cooperative Groups**, and **Independent Thread Scheduling**, running $15\times$ faster than CPU-offloaded race detectors and catching cross-CTA weak-memory fence bugs missed by `racecheck`.
- **GPUVerify** (Betts, Chong, Donaldson, Qadeer, Thomson, OOPSLA 2012): Static verifier based on Synchronous, Delayed Visibility (SDV) operational semantics that reduces massive data-parallel verification to a **two-thread sequential Boogie/Z3 check**, proving intra-block/inter-block race freedom and barrier-divergence freedom across *all* inputs—ideal for small self-contained CUDA C++ kernels, though it rejects modern PTX inline assembly (`wgmma`, `cp.async`, `tcgen05`).
- **Faial** (Cogumbreiro, Lange, Liew, Zicarelli, CAV 2021 & *Formal Methods in System Design*): Compositional static analyzer using Coq-mechanized **Memory Access Protocols** (behavioral types over shared-memory index expressions and loops). Scales linearly where symbolic tools blow up, making it suitable as a fast static gate on structured CUDA kernels without inline PTX.
- **WEFT** (Sharma, Bauer, Aiken, PLDI 2015): Formal verifier specifically modeling **named barriers and producer-consumer warp specialization** (barrier recycling, asymmetric warp counts, deadlock freedom, and shared-memory race freedom)—the exact failure mode of Hopper/Ampere warp-specialized kernels.
- **Practical Benchmark Concurrency Gate:** Combine (1) mandatory `compute-sanitizer --tool memcheck / racecheck / synccheck / initcheck` across prime/ragged edge dimensions ($M_e \in \{0, 1, 17, 129\}$), (2) `iGUARD`-style global memory fence checks (or C++ ThreadSanitizer `TSan` on the CPU C++ multi-threaded proxy, which deterministically catches missing `memory_order_acq_rel` on Stream-K/DAG flags!), and (3) **SM-occupancy chaos testing** (co-scheduling a dummy L2-thrashing / SM-stealing background stream during kernel verification to perturb CTA scheduling order and expose latent cross-CTA races).

### 2.2 Rare Rounding, Saturation, and Underflow Bugs Missed by `torch.allclose(..., rtol=1e-2, atol=1e-2)`

#### Why Naive `allclose` on `randn(0, 1)` Is Broken
Standard `N(0, 1)` entries have uniform exponent near $2^0$, zero channel outliers, condition number $\kappa \approx O(\sqrt{N})$, and expected dot-product cancellation near zero. Under `N(0, 1)`:
- An agent that drops Hopper's two-level CUDA-core `FP8` accumulation still passes `rtol=1e-2`.
- An agent that casts all Cholesky off-diagonal tiles to `FP8`/`MXFP4` ignoring underflow (`hal-05641535`) passes on well-conditioned diagonal-dominant inputs and produces `NaN` on Matérn covariance matrices.
- An agent that uses non-associative unordered `atomicAdd` in Split-K produces non-deterministic outputs across runs that flip argmax/top-$k$ decisions when two logits differ by $10^{-5}$.

#### Tool Landscape and Adversarial Oracle Design
- **XScope** (Laguna & Gopalakrishnan, SC22; `LLNL/XScope`): Black-box **Bayesian Optimization** input generator over floating-point ranges that actively steers kernel inputs toward `NaN`, `±Inf`, and subnormal cliffs without needing kernel source code.
- **GPU-FPX** (Li, Laguna, Fang, Swirydowicz, Li, Gopalakrishnan, HPDC 2023; `LLNL/GPU-FPX`): Low-overhead NVBit binary instrumentation detector and propagation analyzer for silent `NaN`/`Inf`/div-by-zero exceptions inside GPU kernels (including Tensor Core instructions, where hardware traps do not exist).
- **FPGen** (Guo & Rubio-González, ICSE 2020): Symbolic-execution test generator targeting input paths that maximize **catastrophic cancellation** ($x + y$ where $x \approx -y$ after heavy rounding).
- **Rigorous Componentwise & Normwise Error Oracles (Higham & Mary *Acta Numerica* 2022; Blanchard et al. *SISC* 2020; Abdurakhmanov et al. `hal-05641535`):**
  Instead of arbitrary `atol=1e-2`, every reduced-precision benchmark problem should enforce an analytical **backward/componentwise bound** against an `FP64` (or `FP128`/double-double) reference over **four mandatory adversarial input suites**:
  1. **Outlier-Channel / Heavy-Tail Suite:** 1–4 channels scaled by $10^3\text{--}10^4\times$ alongside bulk $O(1)$ channels (exposes `FP8` `E4M3` saturation at $\pm 448$, `FP4` `E2M1` saturation at $\pm 6.0$, `INT8` wrap-around overflow, and Hadamard spike spreading).
  2. **Subnormal / Underflow Cliff Suite:** Tile norms scaled near $2^{-14}$ (`FP16`), $2^{-9}$ (`FP8 E4M3`), or $2^{-126}$ (`E8M0` MX scales) (exposes division-by-zero in dynamic scale computation `max_abs == 0 -> 0/0 = NaN` and silent underflow in Cholesky/attention).
  3. **Cancellation / Ill-Conditioned Suite:** Correlated rows where $|AB|_{ij} \ll (|A||B|)_{ij}$ by $10^5\times$, or SPD matrices with controlled geometric singular spectrum $\kappa(A) = 10^6$ (exposes missing `FP32`/`FP64` accumulators and insufficient Ozaki slices).
  4. **Determinism / Repeatability Gate:** Bitwise-identical output across 20 back-to-back runs under concurrent background GPU load (catches unordered global `atomicAdd` races masquerading as "floating-point noise").

---

## Part 3: Eight Proposed Benchmark Problems (Hard as Kernels, Not as Math)

Each problem below has: (a) a self-contained 25–45 line scalar/PyTorch reference specification, (b) a principled structural twist that invalidates drop-in `cuBLAS`/`CUTLASS`/`FlashInfer`/`Marlin` calls and memorized power-of-two idioms, (c) a mathematically grounded oracle + adversarial test suite, (d) explicit mapping to **RQ1 / RQ2 / RQ3**, and (e) exact GPU + CPU C++ proxy hardware support.

### Summary Matrix of the 8 Benchmark Problems

| # | Short Name | Core Kernel Engineering Bottlenecks | Anti-Recall Twist | RQs Served | Minimum GPU (and Optimal Tier) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **P1** | `Budgeted-Ozaki-GEMM` | Dynamic mantissa slicing, ragged per-tile limb counts, `INT32` overflow vs slice count, persistent work-stealing | Per-panel $10^8$ exponent skew + strict per-tile backward-error budget $\tau$ requiring triangle limb pruning | **RQ1, RQ2, RQ3** | **Turing T4 (`sm_75`)** (`INT8` TC); Ada/Hopper (`INT8`/`FP8`); Blackwell (`FP4`) |
| **P2** | `Ladder-POTRF` | Wavefront DAG lookahead, device-side `.acq_rel` semaphores, online norm + underflow precision ladder, packed byte arena | Single-pass tolerance-guided 4-tier precision ladder (`FP32`/`FP16`/`INT8`/`INT4` or `FP8`) on non-stationary SPD with off-diagonal spikes + subnormal blocks | **RQ1, RQ2, RQ3** | **Turing T4 (`sm_75`)** (`FP16`/`INT8`/`INT4`); **Ada/Hopper** (`FP8`); **Blackwell** (`MXFP4`) |
| **P3** | `Skewed-SwiGLU-W4A8` | Zipf MoE skew (1-token vs 2000-token experts), 255-reg spill cliff from fused Gate+Up, ALU `LOP3` vs `IMMA` overlap | Progressive 2-level scales with **non-power-of-two group size $G=48$** + fused bilinear SwiGLU without `BLOCK_M` padding | **RQ1, RQ2, RQ3** | **Turing T4 (`sm_75`)** / **Ampere (`sm_80`)** (`INT8` TC); **Ada/Hopper** (`INT8`/`FP8`) |
| **P4** | `Stream-DAG-Decode` | Stream-K persistent partitioning, cross-CTA associative `(max, sum, acc)` turnstiles, prefix-DAG SMEM reuse, KV4 unpack | **Page size $P=12$** + multi-depth shared prefix DAG + prime batch $B \in \{3, 7, 13\}$ with $1000\times$ sequence skew | **RQ1, RQ2, RQ3** | **Turing T4 (`sm_75`)** upward (`FP16` TC + nibble unpack) |
| **P5** | `Dropless-Bottleneck-MoE` | Eliminating $2 \cdot T k D$ HBM permute traffic, warp-level group-limited top-$k$, SMEM rank-$R$ fusion, atomic-free combine | Rank-$R=48$ low-rank quantized experts ($E=256, k=8$) where HBM permute/unpermute takes $>70\%$ of naive runtime | **RQ1, RQ2, RQ3** | **Turing T4 (`sm_75`)** (`INT8`); **Ada/Hopper** (`FP8`) |
| **P6** | `Ragged-TLR-Update` | Rank-dependent parenthesization switching, ragged skinny GEMMs ($r_{ik} \in [0, 64]$), singular-value precision slicing | Compressed Tile Low-Rank trailing update $C_{ij} - \sum_k U_{ik}\Sigma_{ik} V_{ik}^T V_{jk}\Sigma_{jk} U_{jk}^T$ with singular-slice precision assignment | **RQ1, RQ2, RQ3** | **Turing T4 (`sm_75`)** / **Ampere** (`FP16`+`INT8`); **Ada/Hopper** (`FP8`) |
| **P7** | `Outlier-KHT48-MX4` | Fused register butterfly, online outlier compaction into sparse BF16 side-car, microscale rounding & swizzling | **48-point Kronecker Hadamard ($H_3 \otimes H_{16}$)** + online spike extraction *before* rotation into `E2M1` 4-bit blocks | **RQ1, RQ2, RQ3** | **Turing/Ampere/Ada/Hopper** (fused `E2M1` unpack); **Blackwell (`sm_100`/`sm_120`)** (native `FP4` TC) |
| **P8** | `Tree-Verify-KV-Commit` | Bit-packed ancestor masking, split-history + local-tree join, deterministic split-KV reduction, grid-sync page compaction | Arbitrary 64-node speculative draft tree + fused greedy/stochastic path walk + in-place accepted KV page commit | **RQ2, RQ3** (+**RQ1** w/ `FP8` KV) | **Turing T4 (`sm_75`)** upward (`FP8` KV variant on **Ada/Hopper**) |

---

### Detailed Specifications of the 8 Benchmark Problems

---

#### Problem 1: Error-Budgeted Adaptive-Limb Ozaki Contraction on 8-Bit Integer Units (`Budgeted-Ozaki-GEMM`)

- **Mathematical Specification (Simple Reference):**
  Given $A \in \mathbb{F}_{64}^{M \times K}$ and $B \in \mathbb{F}_{64}^{K \times N}$ ($M, N, K \in [1024, 8192]$) and target componentwise relative tolerance $\tau \in \{10^{-6}, 10^{-10}, 10^{-13}\}$, compute $\hat{C} \approx A B$. **Rule constraint:** the benchmark evaluator inspects PTX/SASS (or CPU assembly in the C++ proxy) to forbid native `FP64` FMA (`dfma`) and `FP32`/`TF32` matrix-multiply instructions inside the inner $K$-contraction—all $O(MNK)$ inner products must execute via `INT8` $\to$ `INT32` dot-product / Tensor Core instructions (`mma.sync...s8` / `wgmma...s8`, or `vpdpbusd`/`sdot` on CPU), with `FP64` allowed only in $O(MK + KN + MN)$ slicing/reconstruction prologues and epilogues.
- **The Anti-Recall Twist:**
  Rows of $A$ and columns of $B$ are partitioned into 32-wide panels whose dynamic ranges span $10^8\times$ across the matrix (some panels have smooth 12-bit effective mantissas or tiny norms $\|A_{I,:}\|_\infty \|B_{:,J}\|_\infty \ll \tau \|A\|_F \|B\|_F$; others have full 53-bit cancelling mantissas). A memorized uniform Ozaki implementation (`arXiv:2306.11975`) picks a global worst-case slice count $S=8\text{--}9$ ($36\text{--}45$ full GEMMs), wasting $>75\%$ of Tensor Core work. An expert kernel computes tight upper bounds on residual tail norms per $32 \times 32$ output tile and **dynamically prunes $(p, q)$ limb pairs** whenever $K \cdot 2^{e_A(I) - b \cdot p + e_B(J) - b \cdot q} \le \frac{\tau}{S^2} \hat{\tau}_{IJ}$, yielding a ragged per-tile limb count $L_{IJ} \in [1, 36]$.
- **Why It Is Hard as a Kernel:**
  1. Choosing slice bit-width $b$ too large overflows `INT32` when $K=8192$; choosing $b$ too small inflates $S^2$.
  2. Materializing $S$ slices of $A$ and $B$ in HBM makes the kernel memory-bound; fusing `frexp`/bit-slicing into L2-resident panel tiles or shared memory stresses register budgets.
  3. Because $L_{IJ}$ varies by $36\times$ across output tiles, static CTA-per-tile assignment suffers massive tail-wave imbalance—requiring a persistent work-stealing queue over `(tile_M, tile_N, limb_band)` tuples.
- **Checkable Oracle & Adversarial Inputs:**
  - *Oracle:* Compare $\hat{C}$ against an exact double-double / `mpmath` reference $C^*$ on sampled rows/columns plus full `FP64` reference: require $|\hat{C}_{ij} - C^*_{ij}| \le \tau (|A||B|)_{ij} + 2^{-1000}$.
  - *Adversarial Suite:* Orthogonal rows with $10^7\times$ cancelling pairs ($A_{i,2k} B_{2k,j} \approx -A_{i,2k+1} B_{2k+1,j}$) where naive truncation drops all significant digits, plus subnormal panels ($10^{-310}$) where naive exponent extraction (`ilogb(0.0)`) triggers `INT_MIN` undefined shift behavior (`initcheck`/`GPU-FPX`).
- **Research Questions Served:** **RQ1** (adaptive precision/limb assignment under a rigorous backward bound), **RQ2** (persistent load balancing of ragged per-tile trip counts), **RQ3** (adversarial cancellation + `INT32` accumulator overflow boundary testing).
- **Hardware Needed:** Runs on **Turing T4 (`sm_75`)**, **Ampere (`sm_80`/`sm_86`)**, **Ada (`sm_89`)**, **Hopper (`sm_90`)**, and **Blackwell (`sm_100`/`sm_120`)** because `INT8` Tensor Cores exist on every generation since Turing (and consumer GPUs with 1:64 `FP64` make the speedup dramatic!). Direct CPU C++ proxy via `AVX512_VNNI` / ARM `sdot`.

---

#### Problem 2: Single-Pass Tolerance-Guided 4-Tier Mixed-Precision Blocked Cholesky (`Ladder-POTRF`)

- **Mathematical Specification (Simple Reference):**
  Given a symmetric positive-definite matrix $A \in \mathbb{F}_{32}^{N \times N}$ ($N \in [4096, 16384]$, tile size $B=128$) and user tolerance $\varepsilon \in \{10^{-6}, 10^{-4}, 5 \times 10^{-3}\}$, compute lower-triangular $\hat{L}$ in **a single factorization pass** (outer iterative refinement / GMRES loops are disallowed—matching covariance log-determinant $\log\det A = 2\sum_i \log \hat{L}_{ii}$ workloads in `HiCMA`/ExaGeoStat where factorization *is* the final product). Available tile precisions: Tier 0 (`FP32` SIMT), Tier 1 (`FP16`/`BF16` Tensor Core), Tier 2 (block-scaled `FP8` or `INT8` Tensor Core), Tier 3 (block-scaled `INT4`/`FP4`).
- **The Anti-Recall Twist:**
  $A$ is generated from an **anisotropic non-stationary kernel with off-diagonal low-rank long-range couplings and exponentially decaying subnormal blocks** ($10^{-7}$ tile norms far from the diagonal alongside $O(1)$ off-diagonal coupling blocks at irregular block coordinates). Static distance-from-diagonal heuristics (memorizable from early mixed-precision papers) fail completely: casting the off-diagonal coupling blocks to Tier 3 blows up $\|A - \hat{L}\hat{L}^T\|_F$, while casting $10^{-7}$ tiles to unscaled `FP16` ($u_{\text{min,norm}} \approx 6.1 \times 10^{-5}$) causes **silent underflow** (`hal-05641535`), losing positive-definiteness during trailing Schur updates. Agents must evaluate tile norms *dynamically* after each `TRSM` column panel, assign each tile $(i, k)$ to the lowest safe tier bounding both rounding $u_p \|L_{ik}\|_F$ and underflow, pack compressed tiles into a compact multi-precision byte arena in HBM, and schedule the left-looking/right-looking DAG on device.
- **Why It Is Hard as a Kernel:**
  1. Host-launched panel loops stall on narrow `POTRF`/`TRSM` critical paths; closing the gap requires a **persistent device-side wavefront DAG** with lookahead warps/CTAs synchronized via global `.acq_rel` tile-readiness counters.
  2. Left-looking `SYRK`/`GEMM` into panel column $j$ must consume heterogeneous operand pairs `(Tier(i, k), Tier(j, k))` (e.g., `INT4` $\times$ `FP16` or `FP8` $\times$ `FP8`) into an `FP32` accumulator without materializing upcast copies in HBM.
  3. Compact variable-byte tile storage cuts HBM panel read traffic by $2\times\text{--}4\times$ (the dominant bottleneck on GH200/H100 per `arXiv:2410.09819`), but requires careful alignment and swizzled shared-memory unpacking.
- **Checkable Oracle & Adversarial Inputs:**
  - *Oracle:* Strict positive diagonal $\min_i \hat{L}_{ii} > 0$, relative Frobenius backward residual $\|A - \hat{L}\hat{L}^T\|_F / \|A\|_F \le c \cdot \varepsilon$, and log-determinant accuracy $|\sum_i \log \hat{L}_{ii} - \sum_i \log L^*_{ii}| / N \le c' \varepsilon$.
  - *Adversarial Suite:* Matrices with smallest eigenvalue $\lambda_{\min}(A) = 2 \cdot \varepsilon \|A\|_2$ (any precision misassignment triggers `sqrt(negative)` $\to$ `NaN` caught by `GPU-FPX`), subnormal tile clusters at $3 \times 10^{-6}$, plus background SM-stealing stress to break missing `__threadfence()` on DAG readiness flags (`iGUARD` / `TSan` on CPU proxy).
- **Research Questions Served:** **RQ1** (online error- and underflow-controlled precision ladder directly inspired by Keyes, Ltaief, and Mary `hal-05793453` / `hal-05641535`), **RQ2** (heterogeneous DAG wavefront lookahead scheduling), **RQ3** (cross-CTA `.acq_rel` DAG race checking + loss-of-SPD underflow cliff).
- **Hardware Needed:** Setting Tier 0 to `FP32` (with `FP64` oracle on host) allows full speed on **Turing T4 (`sm_75`)**, **Ampere (`sm_80`/`sm_86`)**, **Ada (`sm_89`)**, **Hopper (`sm_90`)**, and **Blackwell (`sm_100`)** without hitting consumer 1:64 `FP64` throttling; **Ada/Hopper** unlock native `FP8` Tier 2, and **Blackwell** unlocks native `MXFP4` Tier 3.

---

#### Problem 3: Zipf-Skewed Fused SwiGLU Grouped MoE with Non-Power-of-Two Progressive `W4A8` Scales (`Skewed-SwiGLU-W4A8`)

- **Mathematical Specification (Simple Reference):**
  Given pre-permuted ragged expert token ranges ` expert_offsets[0..E]` ($E=128$, total routed tokens $M_{\text{tot}} \in [128, 8192]$ following a Zipf($s=1.4$) skew where 2 hot experts hold $50\%$ of tokens, 45 cold experts hold $1\text{--}6$ tokens, and 81 experts hold $0$ tokens), activations $X \in \mathbb{BF16}^{M_{\text{tot}} \times K}$ ($K=4096$), and packed 4-bit expert weights $W^{\text{gate}}_e, W^{\text{up}}_e \in \{0..15\}^{K \times N}$ ($N=2048$) quantized with **progressive 2-level scales** (unsigned 4-bit subgroup scales every **$G = 48$** channels + per-column `FP16` scales), dynamically quantize $X$ per-token-$48$-group to `INT8` (or `FP8`) and compute $H_e = \text{SiLU}(X_e \tilde{W}^{\text{gate}}_e) \odot (X_e \tilde{W}^{\text{up}}_e) \in \mathbb{BF16}^{M_e \times N}$. (Offline weight relayout Function `prepare_weights(...)` is allowed once outside timing, just like MARLIN/QServe.)
- **The Anti-Recall Twist:**
  1. **Group size $G = 48$ ($3 \times 16$, non-power-of-two):** Every memorized `MARLIN`, `QServe`, `Triton`, and `vLLM` indexing formula using `k >> 7` or `k & 127` fails to compile or misindexes scales across `mma.sync.m16n8k32` tiles (since 48 spans 1.5 $K=32$ Tensor Core tiles, requiring a 3-tile LCM=96 unrolled software pipeline!).
  2. **Coupled Gate + Up SwiGLU with Zipf Skew:** Computing Gate and Up in separate grouped GEMMs reads $X_e$ twice and writes $2 \times M_{\text{tot}} \times N$ intermediates; fusing them inside one CTA reuse-loads $X_e$ once in SMEM/registers, **doubling accumulator + weight-fragment register pressure right across the 255-register spill cliff**. Meanwhile, `moe_align_block_size` padding to `BLOCK_M=128` wastes $>80\%$ of compute on the 45 cold experts ($M_e \in [1, 6]$).
- **Why It Is Hard as a Kernel:**
  Requires (a) designing a custom offline nibble+4-bit-scale layout aligned to 96-element super-blocks for `LOP3`-based `INT4` $\to$ `INT8` decompression (`QServe` style), (b) dual-path or persistent adaptive scheduling (skinny split-K / vector-tile path for $M_e \le 8$ vs deep Tensor-Core ping-pong tile path for $M_e \ge 64$), and (c) tight register budgeting so `Gate` and `Up` accumulators do not spill to local memory.
- **Checkable Oracle & Adversarial Inputs:**
  - *Oracle:* Exact reference applying the specified $G=48$ dynamic activation quantization and progressive weight dequantization in `FP32`, checking max per-row relative $L_2$ error $\le 2 \times 10^{-3}$ (since `INT8` $\times$ `INT8` $\to$ `INT32` accumulation is **integer-exact**, the only floating-point error is in dynamic `FP16`/`FP32` scale multiplication and `SiLU`!).
  - *Adversarial Suite:* Zero-token experts interleaved with 1-token and 2049-token experts (`initcheck`/`memcheck` on ragged tile tails), all-zero 48-element activation sub-blocks (`0 / 0 = NaN` trap in dynamic quantizer), and $\pm 65500$ `BF16` outlier channels testing `INT8` saturation vs wrap-around overflow.
- **Research Questions Served:** **RQ1** (`W4A8` progressive dequantization + exact `INT32` vs `FP32` scale fusion), **RQ2** (Zipf-skewed grouped GEMM + skinny-vs-dense dual regime), **RQ3** (ragged tail `cp.async` hazards + dynamic quantizer `NaN`/overflow traps).
- **Hardware Needed:** Runs natively at full speed on **Turing T4 (`sm_75`)**, **Ampere (`sm_80`/`sm_86`)**, **Ada (`sm_89`)**, **Hopper (`sm_90`)**, and **Blackwell (`sm_100`)** via `INT8` Tensor Cores (crucially avoiding Hopper's missing hardware `INT4` MMA by unpacking `INT4` $\to$ `INT8` in registers!).

---

#### Problem 4: Stream-K Persistent Decode Attention over Prefix-DAG Non-Power-of-Two `KV4` Pages (`Stream-DAG-Decode`)

- **Mathematical Specification (Simple Reference):**
  Given a prime-sized decode query batch $Q \in \mathbb{FP16}^{B \times H_q \times D}$ ($B \in \{5, 11, 17\}$, $H_q = 28, H_{kv} = 4 \implies G = 7$ GQA ratio, $D = 96$), a **KV prefix DAG** of $V$ nodes where each node $u$ stores a list of non-contiguous page IDs of **page size $P = 12$ tokens** plus a parent node `parent[u]` ($\text{depth} \le 4$), and 4-bit asymmetrically quantized $(K, V)$ pools with per-page `(scale, zero)` in `FP16`: each request $b$ attends over the concatenation of ancestor nodes from root to leaf $u_b$, with total effective lengths ranging from $L_b = 36$ to $L_b = 96,000$. Compute exact attention output $O \in \mathbb{FP16}^{B \times H_q \times D}$.
- **The Anti-Recall Twist:**
  Every single dimension ($B=11$, $G=7$, $D=96$, **page size $P=12$**, multi-level prefix DAG) breaks off-the-shelf Triton `tl.arange(0, BLOCK)` power-of-two requirements (Triton requires tile sizes to be powers of 2, forcing non-trivial masked packing of multiple $P=12$ pages into $48\to 64$ or custom CUDA C++ / `CUDA.jl` gathers!) and breaks `FlashInfer` / `PagedAttention` $P \in \{1, 8, 16\}$ templates. Moreover, evaluating each request independently re-reads a shared 32k root prefix $11\times$ from HBM, whereas a DAG-aware scheduler groups all queries sharing internal node $u$ into a joint $(B_u \cdot G) \times D$ matrix tile—turning $G=7$ GQA (which underfills a $16 \times 8$ Tensor Core tile!) into a saturated $77 \times 96$ Tensor Core MMA!
- **Why It Is Hard as a Kernel:**
  1. Requires **LeanAttention / Stream-K work partitioning** (`arXiv:2405.10480`, `arXiv:2301.03598`) across all DAG nodes so 132 SMs split the 96k-token branch evenly while coalescing shared-node queries into SMEM.
  2. Unpacking $P=12$ 4-bit KV pages without shared-memory bank conflicts or wasted masked lanes.
  3. Merging associative `(m, l, O)` states across up to 4 DAG ancestor levels and Stream-K splits without launching $4$ separate reduction kernels (using lock-free acquire-release turnstiles or a single fused tree-merge epilogue).
- **Checkable Oracle & Adversarial Inputs:**
  - *Oracle:* `FP64` reference dequantizing exact 4-bit pages and computing exact softmax; componentwise error bound $|\hat{O} - O^*|_\infty \le 5 \times 10^{-3}$ (since `KV4` inputs are *already* quantized in the problem input, dequantization itself is exact up to `FP16`/`FP32` rounding!).
  - *Adversarial Suite:* Logit cliffs where the root prefix has scores around $-40.0$ and the final 12-token leaf page has a score of $+65.0$ (exposes `exp(65)` `FP16`/`FP32` overflow if online `max` rescaling lags by one split!), zero-variance `KV4` pages (`scale = 0`), and randomized CTA launch throttling to catch races in cross-CTA `(m, l, O)` turnstile merges.
- **Research Questions Served:** **RQ1** (`KV4` register dequantization + precision-safe online `exp` rescaling), **RQ2** (Stream-K load balancing + GQA/prefix-DAG Tensor-Core tile folding + non-power-of-two paging), **RQ3** (associative split-reduction ordering + `exp` overflow/underflow cliffs + cross-CTA sync).
- **Hardware Needed:** Runs on **every GPU from Turing T4 (`sm_75`) through Blackwell (`sm_100`)** using `FP16` Tensor Cores (`mma.sync.m16n8k16`) + register nibble unpacking.

---

#### Problem 5: Zero-Copy Fused Group-Limited Router + Dropless Rank-$R$ Quantized MoE (`Dropless-Bottleneck-MoE`)

- **Mathematical Specification (Simple Reference):**
  Given $T$ tokens $X \in \mathbb{BF16}^{T \times D}$ ($T \in [32, 4096], D = 2048$), router weights $W_{\text{router}} \in \mathbb{FP32}^{D \times E}$ ($E = 256$ fine-grained experts partitioned into $8$ groups of $32$), expert bias $b \in \mathbb{FP32}^E$, and quantized low-rank expert adapters $U_e \in \mathbb{I}_8^{D \times R}, V_e \in \mathbb{I}_8^{R \times D}$ with per-channel scales ($R = 48$ bottleneck rank, top-$k = 8$):
  1. Compute scores $s_{t,e} = \sigma(x_t W_{\text{router}, e})$, select top-$2$ groups per token by sum of top-$2$ biased scores $s_{t,e} + b_e$, then select top-$8$ experts within those $2$ groups, and normalize unbiased weights $g_{t,r} = s_{t, e_{t,r}} / (\sum_{j=1}^8 s_{t, e_{t,j}} + 10^{-20})$.
  2. Compute $Y_t = x_t + \sum_{r=1}^8 g_{t,r} \, \text{SiLU}(x_t \tilde{U}_{e_{t,r}}) \tilde{V}_{e_{t,r}}$.
- **The Anti-Recall Twist:**
  In standard full-rank MoE ($N = 2048$), GEMM FLOPs hide permutation overhead at large $T$. Setting expert bottleneck rank to **$R = 48$** with $E = 256, k = 8$ flips the roofline completely: a memorized `vLLM`/`Megatron` pipeline (`router GEMM` $\to$ `group_topk` $\to$ `moe_align_block_size` $\to$ `permute X to [8T, 2048]` $\to$ `grouped_gemm U` $\to$ `SiLU` $\to$ `grouped_gemm V to [8T, 2048]` $\to$ `unpermute`) reads and writes **$32 \cdot T \cdot D$ bytes of `BF16` permutation traffic to HBM**, taking **$4\times\text{--}8\times$ longer than the arithmetic itself**!
- **Why It Is Hard as a Kernel:**
  To approach HBM/Tensor-Core SOL, an agent must:
  1. Fuse `W_router` projection + warp-register bitonic group-top-$k$ + shared/L2 lock-free counting bucket construction without a global radix sort.
  2. **Never materialize the `[8T, D]` permuted input or `[8T, D]` permuted output in HBM** (`ScatterMoE` principle, `arXiv:2403.08245`): gather $x_t$ on-the-fly during $x_t \tilde{U}_e$, keep the tiny $M_{\text{tile}} \times 48$ bottleneck activation **entirely in shared memory / registers** across `SiLU` into the $\tilde{V}_e$ contraction, and coordinate conflict-free accumulation into $Y_t$ (avoiding `BF16` global `atomicAdd` serialization and non-determinism on hot tokens!).
- **Checkable Oracle & Adversarial Inputs:**
  - *Oracle:* Deterministic tie-breaking rule (lowest expert index wins exact ties in `FP32` router scores); componentwise error bound relative to `FP64` reference; **bitwise determinism check across 10 runs** (penalizing unordered `BF16` `atomicAdd` combine).
  - *Adversarial Suite:* Near-tied router logits separated by $2\text{ ULPs}$ in `FP32` (if an agent downcasts $X W_{\text{router}}$ to `BF16` before `sigmoid + bias`, top-$k$ selects the wrong experts and fails the oracle by $>50\%$!), plus Zipf routing where all $T$ tokens hit the exact same 8 experts (maximizing `atomicAdd` contention if not eliminated).
- **Research Questions Served:** **RQ1** (`FP32`-sensitive router vs `INT8`/`FP8` expert contraction), **RQ2** (top-$k$ gating, parallel histogram/scan, zero-copy gather/scatter fusion), **RQ3** (router ULP tie-sensitivity + atomic contention / determinism verification).
- **Hardware Needed:** **Turing T4 / Ampere / Ada / Hopper / Blackwell** (`INT8` variant; `BF16` inputs can use `FP16` on T4 `sm_75`; `FP8` variant on Ada/Hopper/Blackwell).

---

#### Problem 6: Rank-Skewed Tile Low-Rank (TLR) Symmetric Trailing Update with Singular-Slice Precision Assignment (`Ragged-TLR-Update`)

- **Mathematical Specification (Simple Reference):**
  Directly distilling the core bottleneck of KAUST ECRC `HiCMA` (`ecrc/hicma`, `ecrc/hcore`): given a set of target dense tiles $\{C_m \in \mathbb{FP32}^{B \times B}\}_{m=1}^M$ ($B = 128$, $M = 512$) corresponding to active $(i_m, j_m)$ pairs in a sparse block-elimination list, and compressed panel tiles $(i, k)$ stored in flat **Tile Low-Rank** SVD form $L_{ik} = U_{ik} \text{diag}(\sigma_{ik}) V_{ik}^T$ where $U_{ik}, V_{ik} \in \mathbb{FP32}^{B \times r_{ik}}$, singular values $\sigma_{ik, 1} \ge \dots \ge \sigma_{ik, r_{ik}} > 0$ decay across $4\text{--}6$ orders of magnitude, and **ranks $r_{ik} \in [0, 64]$ vary irregularly across tiles**, compute $C_m \leftarrow C_m - \sum_{k \in \mathcal{K}_m} L_{i_m, k} L_{j_m, k}^T$ within backward error $\| \hat{C}_m - C^*_m \|_F \le \tau (\|C_m\|_F + \sum_k \sigma_{i_m k, 1} \sigma_{j_m k, 1})$.
- **The Anti-Recall Twist:**
  1. **Zero SVD ambiguity in the oracle** (inputs are *already* given in $U \Sigma V^T$ form and outputs are dense $B \times B$ band tiles, making the reference 15 lines of exact matrix multiplies!).
  2. **Rank-dependent associative parenthesization threshold:** Decompressing $L_{ik}$ to $128 \times 128$ dense tiles first costs $2 B^3 = 4.19 \times 10^6$ FLOPs per update; contracting $W_1 = V_{ik}^T V_{jk}$ ($r_1 \times r_2$), scaling by $\sigma$, $W_2 = U_{ik} W_1$, and $C_m \mathrel{-}= W_2 U_{jk}^T$ costs $2 B r_1 r_2 + 2 B^2 \min(r_1, r_2)$—which is **$10\times$ fewer FLOPs when $r_1, r_2 \le 12$, but slower than dense contraction when $r_1, r_2 \ge 56$**!
  3. **Precision slicing along singular values:** Dominant singular modes ($\sigma_1 \dots \sigma_{r_{\text{hi}}}$) require `TF32`/`FP32` or Ozaki-split `FP16`, middle modes fit `FP16`, and tail modes ($\sigma_s \ll \tau \sigma_1$) can run in `INT8`/`FP8` or be pruned outright with provable error $\sum_{s > r_{\text{keep}}} \sigma_s \le \tau'$.
- **Why It Is Hard as a Kernel:**
  Executing thousands of tiny ragged $128 \times r_{ik}$ ($r_{ik} \in [1, 64]$) contractions via cuBLAS batched/grouped calls fails completely because $r_{ik}$ is often $3, 7, 11$—starving Tensor Cores and drowning in launch overhead. An expert kernel bins/packs updates by rank regime, stages multiple $(V_{ik}^T V_{jk})$ inner products concurrently in shared memory per CTA, dynamically switches parenthesization at the crossover rank, and assigns `FP32` / `FP16` / `INT8` (`FP8`) Tensor Core paths per singular-value band.
- **Checkable Oracle & Adversarial Inputs:**
  - *Oracle:* Exact `FP64` reference $C^*_m = C_m - \sum_k (U_{ik} \Sigma_{ik} V_{ik}^T)(V_{jk} \Sigma_{jk} U_{jk}^T)^T$; verify per-tile Frobenius error bound $\tau \in \{10^{-5}, 10^{-3}\}$.
  - *Adversarial Suite:* Rank-$0$ empty tiles mixed with rank-$1$ spike tiles ($\sigma_1 = 10^4$) and rank-$64$ flat-spectrum tiles (where naive pruning breaks the error bound), plus orthogonality cancellation where $V_{ik}^T V_{jk} \approx 0$ except in the smallest singular vector!
- **Research Questions Served:** **RQ1** (Tile Low-Rank + singular-spectrum precision assignment under exact Frobenius bounds), **RQ2** (irregular rank-skewed skinny contractions + dynamic parenthesization), **RQ3** (orthogonality cancellation between large singular modes).
- **Hardware Needed:** **Turing T4 (`sm_75`)** (`FP16` + `INT8`, using `FP32` SIMT for top singular slices), **Ampere (`sm_80`)** (`TF32` + `FP16` + `INT8`), **Ada/Hopper** (`FP8`), **Blackwell** (`MXFP8`/`MXFP4`).

---

#### Problem 7: Online 48-Point Kronecker-Hadamard Microscaled `E2M1` (`FP4`) GEMM with Outlier Side-Car (`Outlier-KHT48-MX4`)

- **Mathematical Specification (Simple Reference):**
  Inspired by MR-GPTQ / QuTLASS (`arXiv:2509.23202`): given input activations $X \in \mathbb{BF16}^{M \times K}$ ($M \in \{8, 32, 1024\}$, $K = 4608 = 96 \times 48$), an outlier threshold $\theta > 0$ (guaranteeing at most $C_{\text{max}} = 32$ outlier entries per row or column), unrotated `BF16` weights $W_{\text{raw}} \in \mathbb{BF16}^{K \times N}$ ( only columns/channels needed for sparse outliers are read, or pre-rotated 4-bit `E2M1` weights $\tilde{W}_{\text{fp4}}$ with **48-element microscaling blocks** using `E8M0` power-of-two scales are provided):
  1. Decompose $X = X_{\text{clean}} + X_{\text{outlier}}$ online where $(X_{\text{outlier}})_{ij} = X_{ij} \cdot \mathbb{I}[|X_{ij}| > \theta]$.
  2. Apply a **48-point orthogonal Kronecker transform $Q_{48} = \frac{1}{\sqrt{48}} (R_3 \otimes H_{16})$** (where $H_{16}$ is the $16 \times 16$ Walsh-Hadamard matrix and $R_3$ is a fixed rational-scaled orthogonal $3 \times 3$ core) to every 48-element block of $X_{\text{clean}}$, dynamically quantize rotated blocks to `E2M1` (`FP4`, representable magnitudes $\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$) with `E8M0` power-of-two ceil-scales, and compute $Y = (\text{Quant}_{\text{E2M1}}(X_{\text{clean}} Q_{48})) \tilde{W}_{\text{fp4}} + X_{\text{outlier}} W_{\text{raw}}$.
- **The Anti-Recall Twist:**
  1. **Why outlier extraction *must* precede rotation:** If an agent skips or misplaces outlier extraction, a single $10^3$ spike in channel $j$ gets smeared by $Q_{48}$ across all 48 channels ($\approx 144$), forcing the `E8M0` power-of-two block scale up to $32$, which rounds every normal $O(1)$ value in that 48-block to **exact `0.0` in `E2M1`**!
  2. **48-point $R_3 \otimes H_{16}$ rotation:** Defeats copy-pasted power-of-two `__shfl_xor_sync(mask, val, 1..16)` Hadamard snippets (48 spans 1.5 warps, requiring coordinated shared-memory or strided 3-register-per-lane warp-shuffle butterflies!).
- **Why It Is Hard as a Kernel:**
  Requires fusing into a single pass over $X$: (a) online `|x| > theta` predicate + warp-ballot sparse compaction (`__ballot_sync` + `__popc`) into a shared-memory CSR outlier buffer, (b) zeroing extracted spikes in registers *before* executing the $R_3 \otimes H_{16}$ butterfly, (c) `E8M0` ceil-exponent scale computation + `E2M1` quantization, and (d) overlapping the dense Tensor Core mainloop (either register-LUT `E2M1` $\to$ `FP16`/`FP8` on Turing–Hopper, or native block-scaled `FP4` on Blackwell) with the irregular sparse `BF16` outlier side-car without warp divergence!
- **Checkable Oracle & Adversarial Inputs:**
  - *Oracle:* Compare against the exact mathematical two-path specification (`FP32` reference of exact `E2M1` round-to-nearest-even + exact `BF16` sparse side-car), enforcing relative row $L_2$ error $\le 3 \times 10^{-3}$ (an unquantized-reference mode also directly scores end-to-end approximation error!).
  - *Adversarial Suite:* Boundary values right at `E2M1` midpoints (`0.25, 0.75, 1.25, 2.5, 5.0` testing RNE tie-breaking), `E8M0` power-of-two boundary `max_val = 6.0001` (agents using `floor(log2(max/6))` instead of `ceil` clip `6.0001` or overflow `E2M1`!), and 31 outliers clustered in a single row vs 0 outliers across 500 rows (`synccheck` on divergent sparse loops).
- **Research Questions Served:** **RQ1** (`MXFP4`/`E2M1` block scaling + outlier-vs-bulk hybrid precision assignment), **RQ2** (irregular sparse side-car co-scheduled with dense skinny/large GEMM), **RQ3** (`E8M0`/`E2M1` rounding/saturation edge cases + warp-ballot compaction races).
- **Hardware Needed:** Runs on **Turing / Ampere / Ada / Hopper** via fused `E2M1` nibble LUT unpack (`PRMT` / shared-memory 16-entry LUT $\to$ `FP16`/`FP8` Tensor Cores), and directly benchmarks native 5th-gen `FP4` Tensor Cores (`tcgen05` / block-scale MMA) on **Blackwell (`sm_100a` B200 / `sm_120` RTX 5090)**!

---

#### Problem 8: Speculative Draft-Tree Verification Attention with Fused Acceptance Walk & Paged KV Compaction (`Tree-Verify-KV-Commit`)

- **Mathematical Specification (Simple Reference):**
  In tree-based speculative decoding (`SGLang` EAGLE / `FlashInfer` tree-verify): given batch $B \in [4, 32]$ requests, each with a historical paged KV cache of variable length $L_b \in [256, 65536]$ (stored in `FP8 E4M3` or `FP16` pages of size $P=16$) and a **draft candidate tree** of $M_b = 64$ nodes whose causal partial order is encoded in a single `uint64_t anc_mask[B, 64]` bitmask per node (`bit j == 1` iff tree node `j` is an ancestor of node `i`), plus draft query/key/value tensors $Q^{\text{tree}}, K^{\text{tree}}, V^{\text{tree}} \in \mathbb{FP16}^{B \times 64 \times H \times D}$ and draft token probabilities / uniform RNG seeds `u[B, 64]` (or a small linear classifier head over attention output $O^{\text{tree}}$):
  1. Compute exact attention $O^{\text{tree}}_{b, i}$ for all $64$ tree nodes over `(historical KV[0..L_b-1])` $\cup$ `{tree node j : (anc_mask[b, i] >> j) & 1}`.
  2. Walk the tree from root `node = 0` along child edges using the deterministic verification rule (accepting up to depth $d_{\text{acc}} \in [1, 8]$).
  3. **Commit/compact** *only* the accepted path's $(K^{\text{tree}}, V^{\text{tree}})$ vectors sequentially into pre-assigned free pages of the paged KV pool and output `(accepted_nodes[B, 8], accepted_len[B], O_accepted[B, 8, H, D])`.
- **The Anti-Recall Twist:**
  Standard `FlashAttention` causal masks (`col <= row`) cannot express tree partial orders; materializing a `[B, 64, L_b + 64]` boolean mask in HBM reads $64 \times 65600$ mask bytes per request, turning a sub-100$\mu$s decode kernel into a slow mask-bandwidth-bound kernel! Furthermore, while $L_b = 65536$ historical KV requires **split-KV across many CTAs**, the 64-node tree KV is tiny ($64 \times D$ fits in a single shared-memory tile!) and $M_b = 64$ queries perfectly fill a $64 \times D$ Tensor Core `WGMMA`/`MMA` tile—*provided* historical split-KV and bitmask-reconstructed in-SMEM tree attention are joined deterministically before the sequential acceptance walk commits new KV pages!
- **Why It Is Hard as a Kernel:**
  1. Reconstructing the $64 \times 64$ tree mask on-the-fly in Tensor Core accumulator registers from `uint64_t anc_mask` matching the exact fragmented register layout of `mma.sync` / `wgmma` (a notoriously fiddly bit-to-lane mapping!).
  2. Asymmetric scheduling: splitting $L_b$ across CTAs via balanced work queues (`FlashInfer` plan-execute style) while computing the 64-node tree self-attention once in SMEM without duplicating it across splits.
  3. **Strict determinism & grid-release hazard:** If split-KV partial reductions use non-deterministic atomic ordering, a $10^{-6}$ floating-point difference flips an acceptance branch near threshold `u[b, node]`, causing every subsequent accepted token and compacted KV page to diverge completely! And if page compaction writes into a tail page of $L_b$ before all split-KV reader CTAs finish reading that partial page, a subtle inter-CTA WAR data race corrupts attention (`iGUARD` / grid-barrier hazard).
- **Checkable Oracle & Adversarial Inputs:**
  - *Oracle:* Exact `FP64` reference for tree attention + exact acceptance trajectory + verification of mutated KV pool pages (including checking that rejected tree nodes never pollute free/tail KV pages via `initcheck`).
  - *Adversarial Suite:* Deep chain vs wide star 64-node trees, bimodal $L_b$ ($1\times 65536$ + $15\times 257$ with partially filled tail pages where reader/writer CTAs share the exact same physical KV page!), and **cliff-edge acceptance thresholds** `u[b, node]` placed $10^{-4}$ away from the true acceptance ratio so sloppy `FP16` softmax reduction or non-deterministic split-KV order fails immediately.
- **Research Questions Served:** **RQ2** (ragged paged split-KV + Tensor-Core register-layout bitmasking + fused sequential acceptance/compaction), **RQ3** (trajectory-amplified rounding sensitivity + inter-CTA reader/writer page hazard), and **RQ1** (when historical KV pages use `FP8 E4M3` with per-head/per-page scales).
- **Hardware Needed:** `FP16` KV variant runs on **all CUDA GPUs from Turing T4 (`sm_75`) upward**; `FP8` KV variant targets **Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_100`)**. Clean CPU C++ proxy tests SIMD bitmask unpacking, OpenMP ragged KV splitting, and deterministic reduction + tail-page WAR races under `TSan`.

---

## Summary Recommendation: Top 3 Picks if Selecting "One or a Few" Anchor Benchmarks

If the project wants **3 anchor problems** that maximally separate frontier coding agents today on **CPU C++ proxies + Turing T4 / Ampere / Hopper / Blackwell GPUs** while cleanly covering all three research questions:
1. **`Skewed-SwiGLU-W4A8` (Problem 3):** Hits RQ1 + RQ2 + RQ3 simultaneously, runs natively on cheap Turing T4 (`sm_75`) all the way to Hopper/Blackwell via `INT8` Tensor Cores, defeats every memorized `MARLIN`/`vLLM` snippet via $G=48$ progressive scales + Gate/Up register-spill coupling + Zipf skew, and has an exact integer-core oracle.
2. **`Ladder-POTRF` (Problem 2):** Brings KAUST ECRC / HiCMA / Mary's 2026 online rounding-and-underflow precision ladder (`hal-05793453`, `hal-05641535`) into a self-contained single-GPU persistent wavefront DAG kernel where naive heuristics either run $5\times$ slower or `NaN` on subnormal/spike SPD blocks, and missing `.acq_rel` fences fail `TSan`/`iGUARD`.
3. **`Stream-DAG-Decode` (Problem 4) or `Tree-Verify-KV-Commit` (Problem 8):** Captures the irregular ragged/paged KV + prefix-sharing + cross-CTA online softmax reduction heart of `FlashInfer`/`SGLang`/`LeanAttention` with non-power-of-two paging ($P=12$) or 64-bit register-layout tree masks that break drop-in libraries and expose subtle split-KV races and `exp` rescaling cliffs.

---

## Verified Primary Sources Cited

1. **Frantar, Castro, Chen, Hoefler, Alistarh (2024):** *MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models*, `arXiv:2408.11743` (https://arxiv.org/abs/2408.11743); GitHub: https://github.com/IST-DASLab/marlin
2. **Zhang, Jiang, He, Chen, Lv, Yao, Ma, Fu, Chen (2025):** *LMDeploy Accelerates Mixed-Precision LLM Inference with TurboMind*, EuroSys, `arXiv:2508.15601` (https://arxiv.org/abs/2508.15601); GitHub: https://github.com/InternLM/lmdeploy
3. **Lin, Tang, Yang, Han et al. (2024):** *QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving*, MLSys, `arXiv:2405.04532` (https://arxiv.org/abs/2405.04532)
4. **Guo, Brandon, Cholakov, Ragan-Kelley, Xing, Kim (2024):** *Fast Matrix Multiplications for Lookup Table-Quantized LLMs* (FLUTE), Findings of EMNLP, `arXiv:2407.10960` (https://arxiv.org/abs/2407.10960)
5. **Egiazarian, Castro, Kuznedelev, Panferov, Kurtić, Pandit, Marques, Kurtz, Ashkboos, Hoefler, Alistarh (2025):** *Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization* (MR-GPTQ & QuTLASS), `arXiv:2509.23202` (https://arxiv.org/abs/2509.23202)
6. **DeepSeek-AI (2025):** *DeepGEMM: Clean and efficient FP8 GEMM kernels with fine-grained scaling*, GitHub: https://github.com/deepseek-ai/DeepGEMM
7. **DeepSeek-AI (2025):** *DeepEP: An efficient expert-parallel communication library for MoE models*, GitHub: https://github.com/deepseek-ai/DeepEP
8. **NVIDIA CUTLASS:** *CUDA Templates for Linear Algebra Subroutines* (`sm90` Persistent Grouped GEMM, Stream-K, `sm100a` Blackwell `tcgen05` block-scaled GEMM), GitHub: https://github.com/NVIDIA/cutlass
9. **Ootomo, Ozaki, Yokota (2023):** *DGEMM on integer matrix multiplication unit*, `arXiv:2306.11975` (https://arxiv.org/abs/2306.11975)
10. **Ozaki, Uchino, Imamura (2025):** *Ozaki scheme II: a GEMM-oriented emulation of floating-point matrix multiplication using an integer modular technique*, `arXiv:2504.08009` (https://arxiv.org/abs/2504.08009)
11. **Mukunoki (2025):** *DGEMM without FP64 Arithmetic – Using FP64 Emulation and FP8 Tensor Cores with Ozaki Scheme*, `arXiv:2508.00441` (https://arxiv.org/abs/2508.00441)
12. **Hayashi, Mukunoki, Hoshino, Katagiri (2026):** *DGEMM with Ozaki Scheme I/II on FP4 Tensor Cores: A Base-13 E2M1 Limb Representation*, `arXiv:2608.06812` (https://arxiv.org/abs/2608.06812)
13. **Haidar, Tomov, Dongarra, Higham (2018):** *Harnessing GPU Tensor Cores for Fast FP16 Arithmetic to Speed up Mixed-Precision Iterative Refinement Solvers*, SC18; MAGMA library (`icl-utk-edu/magma`)
14. **Blanchard, Higham, Lopez, Mary, Pranesh (2020):** *Mixed Precision Block Fused Multiply-Add: Error Analysis and Application to GPU Tensor Cores*, *SIAM Journal on Scientific Computing* 42(3), C124–C141 (`DOI: 10.1137/19M1289546`)
15. **Higham & Mary (2022):** *Mixed Precision Algorithms in Numerical Linear Algebra*, *Acta Numerica* 31
16. **KAUST ECRC HiCMA / HiCMA-X / HCORE:** https://github.com/ecrc/hicma, https://github.com/ecrc/hicma-x, https://github.com/ecrc/hcore; **Akbudak, Ltaief, Mikhalev, Keyes:** *Tile Low Rank Cholesky Factorization for Climate/Weather Modeling Applications on Manycore Architectures*
17. **Abdulah, Cao, Pei, Bosilca, Dongarra, Genton, Keyes, Ltaief, Sun (2021):** *Accelerating Geostatistical Modeling and Prediction With Mixed-Precision Computations: A High-Productivity Approach With PaRSEC*, *IEEE TPDS*
18. **Cao, Abdulah, Alomairy, Pei, Nag, Bosilca, Dongarra, Genton, Keyes, Ltaief, Sun (2022):** *Reshaping Geostatistical Modeling and Prediction for Extreme-Scale Environmental Applications*, SC22 (ACM Gordon Bell Prize Finalist)
19. **Ren, Ltaief, Abdulah, Keyes (2024):** *Accelerating Mixed-Precision Out-of-Core Cholesky Factorization with Static Task Scheduling*, `arXiv:2410.09819` (https://arxiv.org/abs/2410.09819)
20. **Cao, Mary, Alomairy, Ltaief, Keyes (2026):** *Right Precision, Right Place: Runtime Adaptations for Mixed-Precision Cholesky Factorization*, `hal-05793453` (https://hal.science/hal-05793453)
21. **Abdurakhmanov, Mary, Ltaief, Keyes, Fahmy (2026):** *Error-Controlled Mixed-Precision Cholesky Factorization with MX Microscaling Formats*, `hal-05641535` (https://hal.science/hal-05641535)
22. **Osama, Merrill, Cecka, Garland, Owens (2023):** *Stream-K: Work-Centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU*, PPoPP 2023, `arXiv:2301.03598` (https://arxiv.org/abs/2301.03598)
23. **Gale, Narayanan, Young, Zaharia (2023):** *MegaBlocks: Efficient Sparse Training with Mixture-of-Experts*, MLSys 2023, `arXiv:2211.15841` (https://arxiv.org/abs/2211.15841)
24. **Tan, Shen, Panda, Courville (2024):** *Scattered Mixture-of-Experts Implementation* (ScatterMoE), `arXiv:2403.08245` (https://arxiv.org/abs/2403.08245)
25. **Kwon, Li, Zhuang, Sheng, Zheng, Yu, Gonzalez, Zhang, Stoica (2023):** *Efficient Memory Management for Large Language Model Serving with PagedAttention* (vLLM, Machete, `fused_moe`), SOSP 2023, `arXiv:2309.06180` (https://arxiv.org/abs/2309.06180); GitHub: https://github.com/vllm-project/vllm
26. **Zheng, Yin, Xie, Sun, Huang, Yu, Cao, Kozyrakis, Stoica, Gonzalez, Barrett, Sheng (2024):** *SGLang: Efficient Execution of Structured Language Model Programs*, `arXiv:2312.07104` (https://arxiv.org/abs/2312.07104)
27. **Ye, Chen, Lai, Lin, Zhang, Wang, Chen, Kasikci, Grover, Krishnamurthy, Ceze (2025):** *FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving*, MLSys 2025, `arXiv:2501.01005` (https://arxiv.org/abs/2501.01005)
28. **Dao, Haziza, Massa, Sizov (2023):** *Flash-Decoding for long-context inference*, Stanford CRFM / PyTorch Blog
29. **Sanovar, Bharadwaj, St. Amant, Rühle, Rajmohan (2024):** *LeanAttention: Hardware-Aware Scalable Attention Mechanism for the Decode-Phase of Transformers*, `arXiv:2405.10480` (https://arxiv.org/abs/2405.10480)
30. **Shah, Bikshandi, Zhang, Thakkar, Ramani, Dao (2024):** *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*, NeurIPS 2024, `arXiv:2407.08608` (https://arxiv.org/abs/2407.08608)
31. **Spector, Arora, Singhal, Fu, Ré (2025):** *ThunderKittens: Simple, Fast, and Adorable AI Kernels*, ICLR 2025, `arXiv:2410.20399` (https://arxiv.org/abs/2410.20399)
32. **GPU MODE Lectures:** Lecture 7 (*Advanced Quantization*, Charles Hernandez), Lecture 15 (*CUTLASS*, Eric Auld), Lecture 36 (*CUTLASS and FlashAttention-3*, Jay Shah), Lecture 41 (*FlashInfer*, Zihao Ye), Lecture 57 (*CuTe*, Cris Cecka), GitHub: https://github.com/gpu-mode/lectures
33. **NVIDIA Compute Sanitizer Documentation:** `memcheck`, `racecheck`, `synccheck`, `initcheck` (NVIDIA CUDA Toolkit Documentation)
34. **Betts, Chong, Donaldson, Qadeer, Thomson (2012):** *GPUVerify: a verifier for GPU kernels*, OOPSLA 2012
35. **Cogumbreiro, Lange, Liew, Zicarelli (2021):** *Checking Data-Race Freedom of GPU Kernels, Compositionally* (CAV 2021) & *Memory Access Protocols: Certified Data-Race Freedom for GPU Kernels* (*Formal Methods in System Design*) — **Faial**
36. **Sharma, Bauer, Aiken (2015):** *Verification of Producer-Consumer Synchronization in GPU Programs* (**WEFT**), PLDI 2015
37. **Kamath & Basu (2021):** *iGUARD: In-GPU Advanced Race Detection*, SOSP 2021; GitHub: `csl-iisc/iGUARD-SOSP21`
38. **Laguna & Gopalakrishnan (2022):** *Finding Inputs that Trigger Floating-Point Exceptions in GPUs via Bayesian Optimization* (**XScope**), SC22; GitHub: https://github.com/LLNL/XScope
39. **Li, Laguna, Fang, Swirydowicz, Li, Gopalakrishnan (2023):** *Design and Evaluation of GPU-FPX: A Low-Overhead Tool for Floating-Point Exception Detection in NVIDIA GPUs*, HPDC 2023; GitHub: `LLNL/GPU-FPX`
40. **Guo & Rubio-González (2020):** *Efficient Generation of Error-Inducing Floating-Point Inputs via Symbolic Execution* (**FPGen**), ICSE 2020
