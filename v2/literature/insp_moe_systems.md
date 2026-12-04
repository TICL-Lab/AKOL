> **Verification & Provenance Note:** Because this environment provides grounded web search (`search_web`) rather than a direct raw-HTTP page fetcher, every source below was verified against live indexed pages returned by `search_web` (arXiv, USENIX, ACM DL, GitHub, LMSYS, Stanford Hazy Research, Thinking Machines Lab, FlashInfer). No paper, author, arXiv ID, or metric was invented from memory; where a search snippet omitted first names or exact path slugs, only the verified text is reported or explicitly marked `UNVERIFIED`.

---

# Literature Survey: Systems and GPU Kernel Challenges in Mixture-of-Experts (2021–Dec 2026)

## 1. Routing as a Systems Problem

### 1.1 Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity
- **Authors:** William Fedus, Barret Zoph, Noam Shazeer
- **Year / Venue:** 2021 (arXiv) / 2022 (JMLR Vol. 23, Paper 120) — `arXiv:2101.03961`
- **URL:** https://arxiv.org/abs/2101.03961
- **Summary:** Simplifies MoE routing from top-2 to deterministic top-1 ("Switch") routing with an auxiliary load-balancing loss and fixed per-expert capacity factors to control token dropping, enabling stable `bfloat16` sparse pretraining up to 1.6T parameters. Achieves up to 7x pretraining speedup over compute-matched dense T5 baselines while cutting router computation and all-to-all dispatch volume in half compared to top-2 routing.
- **Kernel-level difficulty exposed:** Fixed-capacity scatter/gather forces an accuracy-vs-efficiency tradeoff between dropping overflow tokens and wasting compute/bandwidth on zero-padded expert buffers.

### 1.2 Hash Layers For Large Sparse Models
- **Authors:** Stephen Roller, Sainbayar Sukhbaatar, Arthur Szlam, Jason Weston
- **Year / Venue:** 2021 — NeurIPS 2021 (Spotlight), `arXiv:2106.04426`
- **URL:** https://arxiv.org/abs/2106.04426
- **Summary:** Replaces learned gating networks, auxiliary load-balancing losses, and assignment solvers with fixed, balanced random hash functions mapping token IDs/features deterministically to experts. Matches or beats learned MoE routing (Switch/BASE Layers) on language modeling and dialogue tasks without router parameter overhead or gradient instability.
- **Kernel-level difficulty exposed:** Even with zero-cost static hash routing, Zipfian token-frequency skew still produces heavily imbalanced per-expert batch sizes that defeat uniform batched GEMMs.

### 1.3 FastMoE: A Fast Mixture-of-Expert Training System
- **Authors:** Jiaao He, Jiezhong Qiu, Aohan Zeng, Zhilin Yang, Jidong Zhai, Jie Tang
- **Year / Venue:** 2021 — `arXiv:2103.13262`
- **URL:** https://arxiv.org/abs/2103.13262
- **Summary:** First widely adopted open-source PyTorch/GPU distributed MoE training system (used to train the 1.75T-parameter WuDao 2.0 model), decoupling MoE scaling from TPU/Mesh-TensorFlow stacks. Introduces `FMoELinear` with custom CUDA stream management to execute local experts concurrently and overlap all-to-all token exchange across GPUs.
- **Kernel-level difficulty exposed:** Launching per-expert linear kernels across CUDA streams incurs heavy host launch overhead and poor SM utilization when per-expert token counts are small or uneven.

### 1.4 FasterMoE: Modeling and Optimizing Training of Large-Scale Dynamic Pre-Trained Models
- **Authors:** Jiaao He, Jidong Zhai, Tiago Antunes, Haojie Wang, Fuwen Luo, Shangfeng Shi, Qin Li
- **Year / Venue:** 2022 — ACM PPoPP 2022 (pp. 120–134)
- **URL:** https://doi.org/10.1145/3503221.3508418
- **Summary:** Analytically models communication and computation bottlenecks caused by dynamic routing skew in large-scale expert-parallel training, introducing dynamic expert shadowing and fine-grained communication-computation pipelining on top of FastMoE. Achieves 1.37x to 17.87x end-to-end distributed training speedups over ZeRO, GShard, and BASE Layer baselines across varying cluster scales.
- **Kernel-level difficulty exposed:** Runtime routing skew dynamically shifts whether an MoE step is compute-bound (hot expert straggler) or all-to-all bandwidth-bound, invalidating static kernel schedules.

### 1.5 DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale
- **Authors:** Samyam Rajbhandari, Conglong Li, Zhewei Yao, Minjia Zhang, Reza Yazdani Aminabadi, Ammar Ahmad Awan, Jeff Rasley, Yuxiong He
- **Year / Venue:** 2022 — ICML 2022 (Spotlight), `arXiv:2201.05596`
- **URL:** https://arxiv.org/abs/2201.05596
- **Summary:** Combines architectural compression (Pyramid-Residual MoE, up to 3.7x model size reduction) with a dedicated MoE inference stack featuring fused routing/dispatch kernels and hierarchical all-to-all communication. Delivers up to 7.3x lower inference latency/cost than prior MoE serving stacks and up to 4.5x faster / 9x cheaper inference than quality-equivalent dense models.
- **Kernel-level difficulty exposed:** Small-batch MoE inference is dominated by kernel launch latency, token-reordering scatter/gather overhead, and tiny per-expert GEMMs that underutilize Tensor Cores.

### 1.6 Mixture-of-Experts with Expert Choice Routing
- **Authors:** Yanqi Zhou, Tao Lei, Hanxiao Liu, et al.
- **Year / Venue:** 2022 — NeurIPS 2022, `arXiv:2202.09368`
- **URL:** https://arxiv.org/abs/2202.09368
- **Summary:** Inverts token-choice routing so each expert selects its top-$c$ tokens across the batch, guaranteeing exact load balance with zero auxiliary loss while allowing variable compute per token. Achieves >2x faster pretraining convergence than top-1 (Switch) and top-2 (GShard) baselines and outperforms dense T5 models on GLUE/SuperGLUE.
- **Kernel-level difficulty exposed:** While expert-choice makes expert GEMMs perfectly uniform during training, it breaks causal autoregressive decoding (batch size 1 cannot look ahead across future tokens) and requires non-uniform token-side scatter-add combine with variable fan-in per token.

### 1.7 Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts
- **Authors:** Lean Wang, Damai Dai, et al. (DeepSeek-AI)
- **Year / Venue:** 2024 — `arXiv:2408.15664`
- **URL:** https://arxiv.org/abs/2408.15664
- **Summary:** Eliminates the quality-vs-balance tradeoff of auxiliary load-balancing losses by adding a per-expert dynamic bias term exclusively to routing affinity scores prior to top-$k$ selection (while keeping gating weights unbiased). Validated up to 3B parameters and subsequently scaled to DeepSeek-V3 (671B), achieving lower perplexity and stronger downstream accuracy alongside stable hardware load balance without interference gradients.
- **Kernel-level difficulty exposed:** Fused top-$k$ gating kernels must decouple selection logits ($s + b$) from combination weights ($s$), apply cross-batch load histogram reductions, and handle sharper near-ties as biases equalize expert selection frequencies.

### 1.8 Fast Inference of Mixture-of-Experts Language Models with Offloading
- **Authors:** Eliseev, Mazur (first names `UNVERIFIED` in retrieved snippet)
- **Year / Venue:** 2023 — `arXiv:2312.17238`
- **URL:** https://arxiv.org/abs/2312.17238
- **Summary:** Demonstrates running Mixtral-8x7B on consumer GPUs (including free Colab-class VRAM) by combining mixed-precision quantization with an LRU GPU expert cache and speculative expert loading across layers. Exploits temporal routing locality across consecutive decode tokens to hide PCIe transfer latency behind active expert compute.
- **Kernel-level difficulty exposed:** Requires asynchronous DMA weight prefetching overlapped with quantized dequant-GEMM kernels and dynamic cache-table indirection without stalling the GPU compute stream.

### 1.9 Pre-gated MoE: An Algorithm-System Co-Design for Fast and Scalable Mixture-of-Expert Inference
- **Authors:** Ranggi Hwang, Jianyu Wei, Shijie Cao, Changho Hwang, Xiaohu Tang, Ting Cao, Mao Yang
- **Year / Venue:** 2024 — ISCA 2024, `arXiv:2308.12066`
- **URL:** https://arxiv.org/abs/2308.12066
- **Summary:** Co-designs a pre-gating function that predicts next-layer expert activations one layer early so CPU-to-GPU expert weight migrations overlap completely with the current layer's computation. Enables single-GPU inference of large MoE LLMs with minimal memory footprint while preserving model quality and avoiding reactive PCIe stalls.
- **Kernel-level difficulty exposed:** Double-buffered expert weight staging requires tight synchronization between DMA copy engines and compute kernels, plus cache-aware routing metadata management.

### 1.10 MoE-Infinity: Activation-Aware Expert Offloading for Efficient MoE Serving
- **Authors:** Leyang Xue, Yao Fu, Zhan Lu, Chuanhao Sun, Luo Mai, Mahesh K. Marina
- **Year / Venue:** 2024/2025 — `arXiv:2401.14361`
- **URL:** https://arxiv.org/abs/2401.14361
- **Summary:** Introduces sequence- and request-level expert activation tracing paired with a sparsity-aware expert cache and anticipatory prefetcher tailored for personal/single-GPU MoE inference. Exploits skewed reuse and group activation locality across decoding steps to deliver multi-fold per-token latency reductions over vLLM, Ollama, and DeepSpeed offloading baselines.
- **Kernel-level difficulty exposed:** Cache misses at batch-1 decode inject unpredictable PCIe bubbles unless expert execution order is dynamically rescheduled to run cache-hit experts while miss experts stream in.

### 1.11 Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models
- **Authors:** Kamahori et al. (full author list `UNVERIFIED` in retrieved snippet)
- **Year / Venue:** 2024 (arXiv) / ICLR (`UNVERIFIED` year) — `arXiv:2402.07033`
- **URL:** https://arxiv.org/abs/2402.07033
- **Summary:** Observes that at small batch sizes, transferring tiny activation vectors to the CPU and computing cache-miss experts on CPU is faster than transferring multi-hundred-MB expert weight matrices over PCIe to the GPU. Achieves an order-of-magnitude speedup over weight-offloading baselines for running uncompressed MoE models on a single 24 GB GPU.
- **Kernel-level difficulty exposed:** Splits a single MoE layer across heterogeneous GPU and CPU execution engines, requiring low-latency pinned-memory activation round-trips and cross-device combine synchronization.

### 1.12 ProMoE: Fast MoE-based LLM Serving using Proactive Caching
- **Authors:** Xiaoniu Song, Zihang Zhong, Rong Chen, Haibo Chen
- **Year / Venue:** 2024 — `arXiv:2410.22134`
- **URL:** https://arxiv.org/abs/2410.22134
- **Summary:** Replaces reactive expert caching with proactive multi-layer prefetching driven by a learned stride predictor and evaluated via the GoodPred (accuracy + lead-time) metric. Removes expert weight transfers from the inference critical path even on MoE models exhibiting low skew and weak naive temporal locality.
- **Kernel-level difficulty exposed:** Must schedule lightweight predictor inference and multi-layer prefetch DMA queues without contending with active MoE GEMM HBM bandwidth or exhausting staging VRAM.

### 1.13 HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE Inference
- **Authors:** Peng Tang et al.
- **Year / Venue:** 2024 — `arXiv:2411.01433`
- **URL:** https://arxiv.org/abs/2411.01433
- **Summary:** Tackles cache-miss stalls on memory-constrained devices by dynamically substituting lower-precision (e.g., quantized) versions of less critical cache-miss experts to slash PCIe transfer volume, combined with token-level dynamic loading, layer-level prefetching, and sequence-level caching. Built on `llama.cpp`, HOBBIT achieves up to 9.93x decoding speedup over state-of-the-art MoE offloading baselines while preserving accuracy.
- **Kernel-level difficulty exposed:** Forces a single MoE layer to dispatch mixed-precision expert weights (e.g., FP16 hot experts + INT4/INT2 cold experts) concurrently within one forward step.

### 1.14 MoE-Lightning: High-Throughput MoE Inference on Memory-Constrained GPUs
- **Authors:** Shiyi Cao, Ying Sheng, Joseph E. Gonzalez, Matei Zaharia, Ion Stoica
- **Year / Venue:** 2025 — ASPLOS 2025, `arXiv:2411.11217`
- **URL:** https://arxiv.org/abs/2411.11217
- **Summary:** Introduces CGOPipe (CPU-GPU-I/O pipelining with paged expert weights) guided by a Hierarchical Roofline Model (HRM) to optimize batching and offloading for memory-limited GPUs. Delivers up to 10.3x higher throughput than prior offloading systems for Mixtral-8x7B on a single 16 GB T4 GPU while using 2–3x less CPU RAM, and scales Mixtral-8x22B and DBRX to 2–4 T4s.
- **Kernel-level difficulty exposed:** Paged expert weight tables and fine-grained CPU-GPU-I/O overlap require kernels that operate on non-contiguous paged weight blocks while sustaining high batch arithmetic intensity under tight VRAM ceilings.

### 1.15 Klotski: Efficient Mixture-of-Expert Inference via Expert-Aware Multi-Batch Pipeline
- **Authors:** Zhiyuan Fang, Yuegui Huang, Zicong Hong, Yufeng Lyu, Wuhui Chen, Yue Yu, Fan Yu, Zibin Zheng
- **Year / Venue:** 2025 — `arXiv:2502.06888`
- **URL:** https://arxiv.org/abs/2502.06888
- **Summary:** Addresses the fundamental offloading mismatch where per-expert GPU compute time is shorter than host/SSD I/O load time—a problem worsened by naive batching because larger batches activate more experts. Introduces an expert-aware multi-batch pipeline, constraint-sensitive I/O-compute planner, and correlation-aware prefetcher, reporting up to 85.12x throughput improvements over offloading baselines.
- **Kernel-level difficulty exposed:** Reordering expert execution across interleaved micro-batches demands stateful token-buffer management and scatter/gather indexing across partially completed micro-batches.

### 1.16 KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models
- **Authors:** Hongtao Chen, Weiyu Xie, Boxin Zhang, et al. (MADSys Lab, Tsinghua University)
- **Year / Venue:** 2025 — ACM SOSP 2025
- **URL:** https://dl.acm.org/doi/10.1145/3731569.3764843 (Repo: https://github.com/kvcache-ai/ktransformers)
- **Summary:** Runs 671B-parameter MoE models (DeepSeek-V3/R1) on a single consumer GPU + host DRAM by keeping attention and shared experts on GPU while executing sparse routed experts via Intel AMX (~21.3 TFLOPS/socket) / AVX-512 CPU kernels with asynchronous scheduling and Expert Deferral. Achieves 4.62x–19.74x prefill and 1.25x–4.09x decode speedups (~22 tok/s on quantized 671B DeepSeek-R1), with Expert Deferral adding up to 1.45x throughput at <0.5% accuracy drop.
- **Kernel-level difficulty exposed:** Pushing both GPU and CPU to ~100% utilization requires lock-free asynchronous host-device queues, NUMA/AMX tile-packed quantized CPU GEMMs, and deferred activation merging.

### 1.17 Layer-wise MoE Routing Locality under Shared-Prefix Code Generation
- **Authors:** Shun-ichiro Hayashi, Daichi Mukunoki, Tetsuya Hoshino, Takahiro Katagiri
- **Year / Venue:** 2026 — `arXiv:2604.17182`
- **URL:** https://arxiv.org/abs/2604.17182
- **Summary:** Characterizes expert routing locality across consecutive layers and parallel decoding branches (best-of-$N$ / tree-search code generation) sharing a common prompt prefix. Reveals non-uniform layer-wise routing similarity profiles (dipping/peaking across middle layers L14–L20) and quantifies compile-equivalent fork redundancy across branched decode steps.
- **Kernel-level difficulty exposed:** Parallel branched decoding produces partial expert overlap across forks that naive batched MoE kernels fail to coalesce into shared expert weight reads.

### 1.18 ELDR: Expert-Locality-Aware Decode Routing for PD-Disaggregated MoE Serving
- **Authors:** Sangjin Choi, Sukmin Cho, Yifan Xiong, Ziyue Yang, Youngjin Kwon, Peng Cheng
- **Year / Venue:** 2026 — `arXiv:2607.00466`
- **URL:** https://arxiv.org/abs/2607.00466
- **Summary:** Uses expert activation signatures collected during the prefill phase to predict decode-stage expert locality in Prefill-Decode disaggregated MoE clusters. Routes decode requests to workers holding warm caches of those active experts, cutting weight-loading stalls and improving TTFT/TPOT.
- **Kernel-level difficulty exposed:** Prefill kernels must emit lightweight per-request expert-activation histograms/bitmasks with zero critical-path overhead to feed cluster-level decode schedulers.

---

## 2. Complex Forms of MoE

### 2.1 Scaling Vision with Sparse Mixture of Experts (V-MoE)
- **Authors:** Carlos Riquelme, Joan Puigcerver, Basil Mustafa, Maxim Neumann, Rodolphe Jenatton, André Susano Pinto, Daniel Keysers, Neil Houlsby
- **Year / Venue:** 2021 — NeurIPS 2021, `arXiv:2106.05974`
- **URL:** https://arxiv.org/abs/2106.05974
- **Summary:** Replaces dense ViT FFN layers with sparse MoE layers and introduces Batch Prioritized Routing (BPR), ranking image patches by router confidence so capacity-limited experts drop background patches rather than salient tokens. Matches dense ViT accuracy at substantially reduced inference compute across vision benchmarks.
- **Kernel-level difficulty exposed:** Batch Prioritized Routing requires a global cross-token priority sort inside the router before dispatch, serializing dispatch setup and amplifying memory traffic.

### 2.2 Multimodal Contrastive Learning with LIMoE: the Language-Image Mixture of Experts
- **Authors:** Basil Mustafa, Carlos Riquelme, Joan Puigcerver, Rodolphe Jenatton, Neil Houlsby
- **Year / Venue:** 2022 — NeurIPS 2022, `arXiv:2206.02770`
- **URL:** https://arxiv.org/abs/2206.02770
- **Summary:** Extends sparse MoE to joint image-text contrastive training inside a single backbone, introducing entropy-based per-modality load-balancing regularization to prevent modality collapse where images and text segregate unevenly onto overloaded experts.
- **Kernel-level difficulty exposed:** Mixed-modality batches induce severe modality-dependent routing skew (vision patches vs. text tokens hitting disjoint expert subsets), breaking balanced expert-parallel partitioning.

### 2.3 Mixture of Attention Heads: Selecting Attention Heads Per Token (MoA)
- **Authors:** Xiaofeng Zhang, Yikang Shen, Zeyu Huang, Jie Zhou, Wenge Rong, Zhang Xiong
- **Year / Venue:** 2022 — EMNLP 2022, `arXiv:2210.05144`
- **URL:** https://arxiv.org/abs/2210.05144
- **Summary:** Applies conditional MoE routing to Transformer self-attention by dynamically selecting a top-$k$ subset of attention heads per token while sharing key/value projections across heads to keep memory manageable. Improves performance-compute tradeoffs over dense Multi-Head Attention.
- **Kernel-level difficulty exposed:** Token-dependent head selection destroys the uniform `[B, H, S, d_h]` layout assumed by FlashAttention, creating ragged per-head query sets over shared KV caches.

### 2.4 Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints
- **Authors:** Aran Komatsuzaki, Joan Puigcerver, James Lee-Thorp, Carlos Riquelme Ruiz, Basil Mustafa, Joshua Ainslie, Yi Tay, Mostafa Dehghani, Neil Houlsby
- **Year / Venue:** 2023 — ICLR 2023, `arXiv:2212.05055`
- **URL:** https://arxiv.org/abs/2212.05055
- **Summary:** Initializes sparse MoE models by replicating FFN weights from pretrained dense checkpoints and adding a freshly initialized router for continued pretraining. Upcycled T5 and ViT MoEs outperform dense baselines using roughly 50% of the initial dense pretraining compute budget and beat from-scratch MoEs at matched compute.
- **Kernel-level difficulty exposed:** Early upcycled checkpoints exhibit near-identical expert outputs and degenerate router score ties, making routers maximally sensitive to floating-point rounding and tie-breaking kernels.

### 2.5 From Sparse to Soft Mixtures of Experts (Soft MoE)
- **Authors:** Joan Puigcerver, Carlos Riquelme Ruiz, Basil Mustafa, Neil Houlsby
- **Year / Venue:** 2024 — ICLR 2024, `arXiv:2308.00951`
- **URL:** https://arxiv.org/abs/2308.00951
- **Summary:** Replaces discrete top-$k$ routing with fully differentiable continuous slot assignments where each expert processes weighted linear combinations ("slots") of all input tokens, eliminating token dropping and discrete routing instability. Substantially outperforms dense ViTs and both token-choice and expert-choice sparse MoEs on visual recognition with minimal inference latency overhead.
- **Kernel-level difficulty exposed:** Trades sparse gather/scatter for dense softmax dispatch/combine contractions ($[T, E \cdot p]$) whose memory footprint and reduction bandwidth explode at long sequence lengths (and cannot be applied causally in autoregressive decoding without modification).

### 2.6 SwitchHead: Accelerating Transformers with Mixture-of-Experts Attention
- **Authors:** Róbert Csordás, Piotr Piękos, Kazuki Irie, Jürgen Schmidhuber
- **Year / Venue:** 2024 — NeurIPS 2024, `arXiv:2312.07987`
- **URL:** https://arxiv.org/abs/2312.07987
- **Summary:** Applies MoE routing specifically to the value ($V$) and output ($O$) projections of attention heads so the model computes 4x–8x fewer full attention matrices, and composes with MoE FFNs ("SwitchAll") without complex auxiliary balancing losses. Matches dense Transformer perplexity using ~44% of the compute and ~27% of the memory footprint.
- **Kernel-level difficulty exposed:** Couples sparse per-token expert GEMMs directly onto the input and output sides of FlashAttention, demanding fused sparse-V/O projection kernels to avoid extra HBM round-trips.

### 2.7 DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models
- **Authors:** Damai Dai et al. (DeepSeek-AI)
- **Year / Venue:** 2024 — `arXiv:2401.06066`
- **URL:** https://arxiv.org/abs/2401.06066
- **Summary:** Introduces fine-grained expert segmentation (splitting $N$ experts into $mN$ narrower experts with $mK$ active per token) plus always-activated shared experts to isolate common knowledge from specialized routed experts. DeepSeekMoE 16B matches LLaMA-2 7B performance using only ~40% of the compute, establishing the blueprint for modern frontier MoEs.
- **Kernel-level difficulty exposed:** Shrinking expert intermediate width $d_{\text{ff}}$ while multiplying active expert count $k$ lowers arithmetic intensity per expert GEMM, worsens tile quantization on the $N$-dimension, and requires overlapping dense shared-expert compute with sparse routed-expert execution.

### 2.8 DeepSeek-V3 Technical Report
- **Authors:** DeepSeek-AI
- **Year / Venue:** Dec 2024 — `arXiv:2412.19437`
- **URL:** https://arxiv.org/abs/2412.19437
- **Summary:** Scales DeepSeekMoE to 671B total / 37B active parameters (256 routed + 1 shared expert, top-8) with auxiliary-loss-free balancing, group-limited (node-limited to $\le 4$ nodes) routing to cap cross-node all-to-all traffic, and fine-grained FP8 mixed-precision training across 14.8T tokens in ~2.78M H800 GPU-hours with zero irrecoverable loss spikes.
- **Kernel-level difficulty exposed:** Demands a fused two-stage hierarchical top-$g$-group then top-$k$-expert router, fine-grained block-scaled FP8 grouped GEMMs with high-precision promotion, and NVLink/RDMA asymmetric communication kernels.

### 2.9 Mixture-of-Depths: Dynamically Allocating Compute in Transformer-Based Language Models (MoD)
- **Authors:** David Raposo, Sam Ritter, Blake Richards, Timothy Lillicrap, Peter Conway Humphreys, Adam Santoro
- **Year / Venue:** 2024 — `arXiv:2404.02258`
- **URL:** https://arxiv.org/abs/2404.02258
- **Summary:** Uses a per-layer top-$k$ router to select a fixed budget of tokens that execute attention and MLP while remaining tokens bypass the block via residual connections, preserving static tensor shapes during training. Matches dense isoFLOP baselines while achieving up to 50% faster post-training sampling speeds.
- **Kernel-level difficulty exposed:** At inference/decode, dynamic token skipping breaks uniform KV-cache indexing (skipped tokens still need contiguous/masked KV management) and introduces warp/CTA divergence when combined with MoE layers.

### 2.10 Mixture of A Million Experts (PEER)
- **Authors:** Xu Owen He
- **Year / Venue:** 2024 — `arXiv:2407.04153`
- **URL:** https://arxiv.org/abs/2407.04153
- **Summary:** Introduces Parameter Efficient Expert Retrieval (PEER), scaling sparse MoE to over $10^6$ single-neuron (rank-1) experts retrieved efficiently via product-key lookup instead of an $O(N)$ linear router. Outperforms dense FFNs and coarse-grained MoEs on language modeling compute-quality tradeoffs.
- **Kernel-level difficulty exposed:** Turns expert execution from Tensor-Core-friendly GEMMs into ultra-sparse random vector gathers with near-zero arithmetic intensity ($<2$ FLOPs/byte) and severe L2 cache / TLB thrashing unless fused with product-key lookup and cross-token expert deduplication.

### 2.11 HMoE: Heterogeneous Mixture of Experts for Language Modeling (and MoHGE, 2026)
- **Authors:** An Wang et al. (HMoE); Zhicheng Ma, Xiang Liu, Zhaoxiang Liu, Ning Wang, Yi Shen, Kai Wang, Shuming Shi, Shiguo Lian (MoHGE)
- **Year / Venue:** Aug 2024 / EMNLP 2025 (`arXiv:2408.10681`); Apr 2026 (`arXiv:2604.23108`)
- **URL:** https://arxiv.org/abs/2408.10681 | https://arxiv.org/abs/2604.23108
- **Summary:** Replaces homogeneous fixed-width experts with experts of heterogeneous hidden dimensions (and grouped heterogeneous allocation in MoHGE) paired with objectives encouraging activation of smaller experts on simpler tokens. Achieves lower validation loss with fewer activated parameters than homogeneous MoE baselines.
- **Kernel-level difficulty exposed:** Breaks uniform-`N` grouped GEMM assumptions (like DeepGEMM's fixed $N,K$), forcing either wasteful zero-padding to the largest expert width or multi-bucket kernel launches with severe SM wave fragmentation.

### 2.12 MoE++: Accelerating Mixture-of-Experts Methods with Zero-Computation Experts
- **Authors:** Peng Jin, Bo Zhu, Li Yuan, Shuicheng Yan
- **Year / Venue:** 2025 — ICLR 2025, `arXiv:2410.07348`
- **URL:** https://arxiv.org/abs/2410.07348
- **Summary:** Augments standard FFN experts with three zero-computation expert types—zero (discard), copy (skip), and constant (lightweight vector replacement)—plus gating residuals, replicating negligible-parameter zero-compute experts across all GPUs to cut communication. Improves language-modeling quality while delivering 1.1x–2.1x higher expert forward throughput than vanilla MoEs.
- **Kernel-level difficulty exposed:** Requires fused dispatch kernels that route tokens onto divergent hardware paths (full GEMM vs. bypass copy vs. broadcast constant add) without materializing empty GEMM tiles or extra synchronization barriers.

### 2.13 MoH: Multi-Head Attention as Mixture-of-Head Attention
- **Authors:** Peng Jin, Bo Zhu, Li Yuan, Shuicheng Yan
- **Year / Venue:** 2024 — `arXiv:2410.11842`
- **URL:** https://arxiv.org/abs/2410.11842
- **Summary:** Formulates Multi-Head Attention as a weighted summation over shared and dynamically routed top-$k$ attention heads, supporting continued pretraining of dense checkpoints (e.g., LLaMA-3-8B) as well as ViT and DiT models. Operates with 50%–90% active heads per token while matching or outperforming dense baselines.
- **Kernel-level difficulty exposed:** Sparse per-token head masks force FlashAttention kernels to either skip/mask head blocks dynamically (causing load imbalance across warps) or compact active queries per head at runtime.

### 2.14 Ultra-Sparse Memory Network (UltraMem) & UltraMemV2
- **Authors:** Zihao Huang, Qiyang Min, Yu Bao, et al. (ByteDance Seed)
- **Year / Venue:** ICLR 2025 (`arXiv:2411.12364`) & ICLR 2026 (`arXiv:2508.18756`)
- **URL:** https://arxiv.org/abs/2411.12364 | https://arxiv.org/abs/2508.18756
- **Summary:** Replaces FFN experts with millions of ultra-sparse memory slots accessed via Tucker-decomposed query-key retrieval (TDQKR) and implicit value expansion; UltraMem achieves 2x–6x faster decoding than MoE, while UltraMemV2 scales to 120B total / 2.5B active parameters matching 8-expert MoE quality with +1.6/+6.2/+7.9 gains on long-context, multi-round, and in-context memory benchmarks.
- **Kernel-level difficulty exposed:** Fusing Tucker-decomposed multi-index retrieval with sparse value lookup and FFN value expansion exposes severe irregular HBM access latency and requires custom coalesced lookup-and-reduce kernels.

### 2.15 Low-Rank & LoRA Expert Kernels: Punica, S-LoRA, MixLoRA, and MoLoRA
- **Authors:** Punica (`arXiv:2310.18547`); S-LoRA (`arXiv:2311.03285`); MixLoRA (`arXiv:2404.15159`); Shrey Shah, Justin Wagle (MoLoRA, `arXiv:2603.15965`)
- **Year / Venue:** 2023–2026 — `arXiv:2310.18547`, `arXiv:2311.03285`, `arXiv:2404.15159`, `arXiv:2603.15965`
- **URL:** https://arxiv.org/abs/2310.18547 | https://arxiv.org/abs/2311.03285 | https://arxiv.org/abs/2404.15159 | https://arxiv.org/abs/2603.15965
- **Summary:** Punica (segmented gather-matmul-scatter CUDA kernels) and S-LoRA (unified paging + heterogeneous-rank tensor-parallel kernels) enabled serving thousands of per-sequence LoRA adapters; MixLoRA embedded LoRA modules as internal FFN MoE experts; MoLoRA (Mar 2026) generalizes to per-token routing across independently trained composable LoRA adapters.
- **Kernel-level difficulty exposed:** Per-token heterogeneous-rank LoRA routing combines tiny skinny GEMMs ($r \in [4, 64]$), non-contiguous paged adapter memory, and base-model projection fusion—rendering standard Tensor Core tile sizes (128x128) hugely wasteful.

### 2.16 Multimodal & Omnimodal MoEs: MoE-LLaVA and Uni-MoE-2.0-Omni
- **Authors:** Bin Lin, Zhenyu Tang, Yang Ye, Jiaxi Cui, Bin Zhu, Peng Jin, Junwu Zhang, Munan Ning, Li Yuan (`MoE-LLaVA`); Yunxin Li, Xinyu Chen, Shenyuan Jiang, Haoyuan Shi, Zhenyu Liu, Xuanyu Zhang, Nanhao Deng, Zhenran Xu, Yicheng Ma, Meishan Zhang, et al. (`Uni-MoE-2.0-Omni`)
- **Year / Venue:** Jan 2024 (`arXiv:2401.15947`) & Nov 2025 (`arXiv:2511.12609`)
- **URL:** https://arxiv.org/abs/2401.15947 | https://arxiv.org/abs/2511.12609
- **Summary:** MoE-LLaVA scales vision-language models sparsely via MoE-Tuning with constant active parameter budgets; Uni-MoE-2.0-Omni scales omnimodal (text/image/audio/video) models using dynamic-capacity MoE routing across heterogeneous modality token streams.
- **Kernel-level difficulty exposed:** Long contiguous runs of image/audio/video tokens inside a mixed batch trigger bursty, modality-skewed expert hotspots that spike tail latency in grouped GEMMs and EP all-to-all buffers.

---

## 3. GPU Kernels for MoE

### 3.1 MegaBlocks: Efficient Sparse Training with Mixture-of-Experts
- **Authors:** Trevor Gale, Deepak Narayanan, Cliff Young, Matei Zaharia
- **Year / Venue:** 2023 — MLSys 2023, `arXiv:2211.15841`
- **URL:** https://arxiv.org/abs/2211.15841
- **Summary:** Reformulates dropless MoE (dMoE) computation as block-sparse matrix multiplication (and grouped GEMM) using custom GPU kernels, completely eliminating token dropping and capacity-factor zero-padding waste. Delivers up to 40% end-to-end training speedup over Tutel and >2x over dense Megatron-LM while preserving full model quality.
- **Kernel-level difficulty exposed:** Constructing block-sparse metadata (CSR/block topology) and load-balancing variable-row blocks across thread blocks without padding waste or tail-wave stragglers.

### 3.2 QMoE: Practical Sub-1-Bit Compression of Trillion-Parameter Models
- **Authors:** Elias Frantar, Dan Alistarh
- **Year / Venue:** 2023 — `arXiv:2310.16795`
- **URL:** https://arxiv.org/abs/2310.16795
- **Summary:** Compresses trillion-parameter MoEs (1.6T SwitchTransformer-c2048) to ~0.8 bits per parameter (~20x compression) co-designed with bespoke CUDA decoding/dequantization kernels. Enables single-server inference on commodity GPUs (4x A6000 or 8x RTX 3090) with only ~5% decoding overhead over uncompressed compute.
- **Kernel-level difficulty exposed:** Unpacking variable-length / sub-1-bit entropy-coded weight streams inside registers at full HBM bandwidth without warp divergence or register spills.

### 3.3 ScatterMoE: Scattered Mixture-of-Experts Implementation
- **Authors:** Shawn Tan, Yikang Shen, Rameswar Panda, Aaron Courville
- **Year / Venue:** 2024 — `arXiv:2403.08245` (Repo: https://github.com/shawntan/scattermoe)
- **URL:** https://arxiv.org/abs/2403.08245
- **Summary:** Introduces Triton-based `ParallelLinear` kernels that fuse scatter/gather token indexing directly into grouped expert GEMMs, avoiding both zero-padding and explicit permuted activation tensor copies. Achieves lower memory footprint and higher throughput than MegaBlocks across training and inference and generalizes cleanly to Mixture-of-Attention (MoA).
- **Kernel-level difficulty exposed:** Fusing indirect gather/scatter pointer arithmetic into GEMM inner loops risks uncoalesced memory loads and breaks hardware TMA bulk-copy alignment on Hopper/Blackwell.

### 3.4 Lancet: Accelerating Mixture-of-Experts Training via Whole Graph Computation-Communication Overlapping
- **Authors:** Chenyu Jiang et al.
- **Year / Venue:** 2024 — MLSys 2024, `arXiv:2404.19429`
- **URL:** https://arxiv.org/abs/2404.19429
- **Summary:** Compiler-level optimization that analyzes whole-graph data dependencies across MoE training to schedule non-MoE forward ops and backward weight-gradient computations concurrently with MoE all-to-all transfers. Significantly hides communication latency that single-layer overlap schemes leave exposed.
- **Kernel-level difficulty exposed:** Coarse graph-level overlap still suffers SM contention when concurrent NCCL kernels compete with GEMM kernels for SMs and L2 bandwidth.

### 3.5 Flux: Fast Software-based Communication Overlap on GPUs Through Kernel Fusion
- **Authors:** Li-Wen Chang, Wenlei Bao, et al. (ByteDance / Peking University)
- **Year / Venue:** 2024 — `arXiv:2406.06858`
- **URL:** https://arxiv.org/abs/2406.06858
- **Summary:** Over-decomposes collective communication and dependent GEMMs into tile-level micro-tasks fused directly into custom CUTLASS + NVSHMEM kernels, laying the foundation for ByteDance's MoE overlap stack (COMET). Hides tensor/expert-parallel communication behind GEMMs with minimal compute degradation.
- **Kernel-level difficulty exposed:** Tile-level producer-consumer synchronization over NVSHMEM requires fine-grained signal flags, careful memory-consistency fencing, and tuning tile granularity against network packetization efficiency.

### 3.6 MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models
- **Authors:** Elias Frantar et al.
- **Year / Venue:** 2024 (arXiv) / PPoPP — `arXiv:2408.11743`
- **URL:** https://arxiv.org/abs/2408.11743
- **Summary:** Designs an FP16xINT4 dequant-fused GEMM kernel using asynchronous global loads, circular shared-memory pipelining, and Tensor-Core-fragment weight repacking, sustaining near-ideal ~4x memory-bandwidth speedups up to batch sizes 16–32 (and up to 2.8x end-to-end speedup in vLLM). Forms the core building block for W4A16 fused MoE kernels (`fused_marlin_moe`) in vLLM and SGLang.
- **Kernel-level difficulty exposed:** Extending MARLIN's bit-level INT4-to-FP16 ALU dequantization pipeline to grouped MoE requires handling ragged per-expert $M_e$ tiles, global reduction buffers for split-K, and zero-overhead expert pointer switching.

### 3.7 FlashInfer (and Blackwell NVFP4 / MXFP4 `fused_moe` Backends)
- **Authors:** Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, Luis Ceze
- **Year / Venue:** 2025 — MLSys 2025 (`arXiv:2501.01005`) & FlashInfer 2025–2026 Blackwell MoE stack
- **URL:** https://arxiv.org/abs/2501.01005 (Docs: https://flashinfer.ai)
- **Summary:** JIT-compiled serving kernel engine integrated into vLLM and SGLang, expanded in 2025–2026 with unified `flashinfer.fused_moe` backends (CUTLASS, CuTeDSL, TRT-LLM) supporting Blackwell SM100/SM120 NVFP4 (E2M1, 16-element block scales) and MXFP4 (32-element block scales, W4A4 and W4A8). Delivers 2x–3.5x memory-bandwidth efficiency over BF16 across batch sizes 1 to 4096 while maintaining CUDA-graph compatibility.
- **Kernel-level difficulty exposed:** Fusing online activation quantization, block-scale interleaving (`float8_e4m3fn` `[M, H/16]`), SwiGLU, and requantization inside warp-specialized Blackwell persistent GEMMs across a 4000x batch-size range.

### 3.8 DeepGEMM: Clean and Efficient FP8 GEMM Kernels with Fine-Grained Scaling
- **Authors:** DeepSeek-AI
- **Year / Venue:** Feb 2025 — Open-source release (`deepseek-ai/DeepGEMM`)
- **URL:** https://github.com/deepseek-ai/DeepGEMM
- **Summary:** Compact (~300 LOC core) JIT-compiled Hopper `sm_90a` FP8 GEMM library featuring contiguous M-grouped GEMMs (training/prefill), CUDA-graph-friendly masked M-grouped GEMMs (decode), and two-level WGMMA-to-CUDA-core FP32 accumulation to overcome Hopper's 14-bit FP8 Tensor Core mantissa truncation. Achieves >1,350 FP8 TFLOPS on H800/H100 GPUs.
- **Kernel-level difficulty exposed:** Balancing periodic CUDA-core FP32 promotion overhead against WGMMA throughput, managing TMA alignment constraints on NT layouts, and early-exiting masked CTAs without stalling persistent waves.

### 3.9 DeepEP: An Efficient Expert-Parallel Communication Library
- **Authors:** DeepSeek-AI
- **Year / Venue:** Feb 2025 — Open-source release (`deepseek-ai/DeepEP`)
- **URL:** https://github.com/deepseek-ai/DeepEP
- **Summary:** Provides dedicated high-throughput kernels (prefill/training) exploiting asymmetric NVLink-to-RDMA bandwidth forwarding for group-limited routing, alongside pure-RDMA low-latency dispatch/combine kernels (decode) supporting FP8 payloads, SM-count control, and zero-SM hook-based compute overlap.
- **Kernel-level difficulty exposed:** Driving full IB/RoCE RDMA injection directly from GPU threads with low latency while capping SM consumption so grouped GEMMs retain nearly all compute SMs.

### 3.10 Comet: Fine-grained Computation-communication Overlapping for Mixture-of-Experts
- **Authors:** Shulai Zhang, Ningxin Zheng, Haibin Lin, Ziheng Jiang, Wenlei Bao, Chengquan Jiang, Qi Hou, Weihao Cui, Size Zheng, Li-Wen Chang, Quan Chen, Xin Liu
- **Year / Venue:** 2025 — MLSys 2025, `arXiv:2502.19811`
- **URL:** https://arxiv.org/abs/2502.19811
- **Summary:** Targets the up to 47% execution time consumed by MoE all-to-all communication via tile-level data-dependency rescheduling, adaptive workload assignment, and SM-partitioned producer-consumer overlap (open-sourced inside ByteDance's FLUX). Accelerates single MoE layers by 1.96x and end-to-end execution by 1.71x across production clusters of tens of thousands of GPUs.
- **Kernel-level difficulty exposed:** Partitioning SMs between communication and grouped GEMM without inducing wave quantization stalls or thread-block contention across varying token shapes.

### 3.11 Triton-distributed: Programming Overlapping Kernels on Distributed AI Systems with the Triton Compiler
- **Authors:** Size Zheng, Wenlei Bao, Qi Hou, Xuegui Zheng, Jin Fang, Chenhui Huang, Tianqi Li, Haojie Duanmu, Renze Chen, Ruifan Xu, Yifan Guo, Ningxin Zheng, Ziheng Jiang, Xinyi Di, Dongyang Wang, Jianxi Ye, Haibin Lin, Li-Wen Chang, Liqiang Lu, Yun Liang, Jidong Zhai, Xin Liu
- **Year / Venue:** 2025 — `arXiv:2504.19442` (Repo: https://github.com/ByteDance-Seed/Triton-distributed)
- **URL:** https://arxiv.org/abs/2504.19442
- **Summary:** Extends OpenAI Triton with native OpenSHMEM-compliant communication primitives (NVSHMEM, NCCL GIN, RDMA/IB) so developers can write portable, tile-centric overlapping MoE megakernels in Python across NVIDIA Hopper/Blackwell and AMD GPUs.
- **Kernel-level difficulty exposed:** Compiling high-level tile programs down to deadlock-free, hardware-ordered remote memory puts/waits interleaved with asynchronous Tensor Core pipelines.

### 3.12 FlashDMoE (FlashMoE): Fast Distributed MoE in a Single Kernel
- **Authors:** Osayamen Jonathan Aimuyo, Byungsoo Oh, Rachee Singh
- **Year / Venue:** 2025 — `arXiv:2506.04667`
- **URL:** https://arxiv.org/abs/2506.04667
- **Summary:** Fuses the entire distributed MoE layer—gating, device-initiated one-sided (R)DMA dispatch, expert GEMMs, and combine—into a single GPU-resident persistent kernel using an actor model specializing warps/blocks into Processors, Schedulers, and Subscribers. On 8x H100 (up to 128 experts, 16K sequence), delivers up to 6x–9x higher GPU utilization and lower latency over Megatron-LM and DeepEP baselines (even running FP32 vs. FP16 baselines).
- **Kernel-level difficulty exposed:** Designing an in-kernel dynamic actor scheduler across warps/CTAs with symmetric in-place tensor padding and device-initiated network transfers without starving compute actors or deadlocking on finite SM residency.

### 3.13 Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B (and High-Throughput Follow-up)
- **Authors:** Benjamin Spector, Jordan Juravsky, Stuart Sul, Owen Dugan, Dylan Lim, Dan Fu, Simran Arora, Chris Ré (Hazy Research, Stanford)
- **Year / Venue:** May 2025 (and Sep 2025 follow-up) — Hazy Research Blog
- **URL:** https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles (exact slug verified via search; `stanford.edu` domain)
- **Summary:** Demonstrates that launching ~100 separate CUDA kernels per decode step creates severe launch/drain bubbles capping H100 batch-1 memory-bandwidth utilization at ~50%. Merging the entire forward pass into a single persistent megakernel pushes H100 memory-bandwidth utilization to 78% (>1.5x faster), inspiring the 2025–2026 wave of MoE megakernels.
- **Kernel-level difficulty exposed:** Eliminating inter-kernel barriers requires building an on-device task-dependency queue and lightweight cross-SM synchronization inside a single launch without sacrificing register allocation.

### 3.14 SonicMoE: Accelerating MoE with IO and Tile-aware Optimizations
- **Authors:** Wentao Guo, Mayank Mishra, Xinle Cheng, Ion Stoica, Tri Dao (Dao-AILab)
- **Year / Venue:** Dec 2025 — `arXiv:2512.14080`
- **URL:** https://arxiv.org/abs/2512.14080
- **Summary:** Introduces IO-overlapped MoE kernels, tile-aware token rounding to eliminate grouped-GEMM padding waste under high sparsity, and activation-caching elimination cutting MoE backward activation memory by up to 45% using CUTLASS/CuTeDSL/QuACK on Hopper and Blackwell GPUs. Substantially outperforms ScatterMoE on fine-grained high-sparsity MoEs.
- **Kernel-level difficulty exposed:** Co-designing forward/backward activation recomputation and tile-aligned token rounding to keep memory IO overlapped with Tensor Core pipelines on narrow fine-grained experts.

### 3.15 MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs (Mirage Persistent Kernel)
- **Authors:** Xinhao Cheng, Zhihao Zhang, Yu Zhou, Jianan Ji, Jinchen Jiang, Zepeng Zhao, Ziruo Xiao, Zihao Ye, Yingyi Huang, Ruihang Lai, Hongyi Jin, Bohan Hou, Mengdi Wu, Yixin Dong, Anthony Yip, Songting Wang, Wenqin Yang, Xupeng Miao, Tianqi Chen, Zhihao Jia
- **Year / Venue:** Dec 2025 — `arXiv:2512.22219` (Repo: https://github.com/mirage-project/mirage)
- **URL:** https://arxiv.org/abs/2512.22219
- **Summary:** Compiler and decentralized in-kernel runtime that automatically lowers multi-GPU LLM and MoE inference programs into a single persistent megakernel using an SM-level task graph and cross-operator software pipelining. Cuts end-to-end decode latency by ~1.7x+ over traditional kernel-per-operator serving engines with minimal Python configuration.
- **Kernel-level difficulty exposed:** Automatically compiling heterogeneous operators (attention, router, grouped MoE GEMMs, collectives) into one unified register/shared-memory budget without instruction-cache thrashing or runtime scheduler overhead.

### 3.16 Muse Spark Open Ultrafast: Pushing Beyond 1,000 Tokens per Second
- **Authors:** LMSYS / SGLang Team
- **Year / Venue:** Nov 2026 — LMSYS Blog
- **URL:** https://lmsys.org/blog/2026-11-11-muse-spark-open-ultrafast/
- **Summary:** Hand-crafted CUDA C++/PTX persistent per-layer megakernel for Meta's 816B-parameter (42B active, 256 experts, top-8, NVFP4) Muse Spark Open MoE running on 8x GB300 Blackwell GPUs. Slashes kernel launches per decode step from ~1,450 down to 97, jumping batch-1 decoding from 517 tok/s to 1,109 tok/s via N-sharded MoE GEMMs, warp-specialized KV/weight prefetching, overlapped FP4/BF16 all-gather, and dedicated instruction-cache warming warps.
- **Kernel-level difficulty exposed:** Exposes "the curse of big kernels"—large persistent MoE megakernels suffer L1 instruction-cache miss stalls unless specific warps actively prefetch and warm instruction paths alongside data/weight pipelines.

### 3.17 vLLM Modular `fused_moe` Triton Pipeline
- **Authors:** vLLM Project Contributors
- **Year / Venue:** 2024–2026 — Open-source production stack (`vllm.model_executor.layers.fused_moe`)
- **URL:** https://github.com/vllm-project/vllm (and https://vllm.ai)
- **Summary:** Production Triton fused-MoE kernel family refactored into a modular `[Router] -> [Quantize-Dispatch] -> [Permute-Experts-Unpermute] -> [Combine]` pipeline supporting FP16/BF16/FP8/INT4/FP4 and DP+EP backends across NVIDIA and AMD GPUs.
- **Kernel-level difficulty exposed:** Maintaining portable single-source Triton tile configurations (`BLOCK_SIZE_M/N/K`, `GROUP_SIZE_M`) that simultaneously saturate memory bandwidth at batch 1 and Tensor Core TFLOPS at batch 4096 across vastly different expert counts.

---

## 4. Distributed MoE Systems

### 4.1 Tutel: Adaptive Mixture-of-Experts at Scale
- **Authors:** Changho Hwang et al. (Microsoft)
- **Year / Venue:** 2023 — MLSys 2023, `arXiv:2206.03382`
- **URL:** https://arxiv.org/abs/2206.03382
- **Summary:** Open-source distributed MoE stack introducing 2D hierarchical (2DH) All-to-All and Flexible All-to-All algorithms tailored to intra-node NVLink/PCIe and inter-node InfiniBand hierarchies, alongside dynamic parallelism switching without rebuilding compute graphs.
- **Kernel-level difficulty exposed:** Hierarchical 2D all-to-all requires staging intra-node gather/scatter permutations into contiguous relay buffers so inter-node RDMA transfers avoid fragmented tiny messages.

### 4.2 FlexMoE: Scaling Large-scale Sparse Pre-trained Model Training via Dynamic Device Placement
- **Authors:** Xiaonan Nie, Xupeng Miao, Zilong Wang, Zichao Yang, Jilong Xue, Lingxiao Ma, Gang Cao, Bin Cui
- **Year / Venue:** 2023 — ACM SIGMOD 2023, `arXiv:2304.03946`
- **URL:** https://arxiv.org/abs/2304.03946
- **Summary:** Monitors live routing skew during training and dynamically replicates hot experts and adjusts logical-to-physical device placement at runtime, outperforming static placement systems like DeepSpeed and FasterMoE.
- **Kernel-level difficulty exposed:** Runtime expert replication requires dispatch/combine kernels to support many-to-many logical-to-physical expert indirection tables and dynamic token splitting across replicas.

### 4.3 SmartMoE: Efficiently Training Sparsely-Activated Models through Combining Offline and Online Parallelization
- **Authors:** Mingshu Zhai, Jiaao He, Zixuan Ma, Zan Zong, Runqing Zhang, Jidong Zhai
- **Year / Venue:** 2023 — USENIX ATC 2023
- **URL:** https://www.usenix.org/conference/atc23/presentation/zhai-mingshu
- **Summary:** Decomposes hybrid 3D+EP auto-parallelization into offline static candidate pools and lightweight online selection driven by data-sensitive performance modeling of dynamic expert placement. Achieves up to 1.88x end-to-end training speedup over FasterMoE across up to 64 GPUs.
- **Kernel-level difficulty exposed:** Switching expert placement/parallelism plans online requires low-overhead weight migration and dynamic re-indexing of all-to-all send/recv counts without stalling training steps.

### 4.4 Accelerating Distributed MoE Training and Inference with Lina
- **Authors:** Jiamin Li, Yimin Jiang, Yibo Zhu, Cong Wang, Hong Xu
- **Year / Venue:** 2023 — USENIX ATC 2023
- **URL:** https://www.usenix.org/conference/atc23/presentation/li-jiamin
- **Summary:** Uses tensor partitioning to prioritize blocking MoE all-to-all transfers over concurrent all-reduce traffic during training, and exploits skewed expert popularity for dynamic inference resource scheduling. On A100 clusters, speeds up MoE training by up to 1.73x and cuts 95th-percentile inference latency by an average of 1.63x.
- **Kernel-level difficulty exposed:** Micro-partitioned all-to-all scheduling introduces extra split/concat buffer kernels and demands fine-grained stream prioritization to prevent NCCL bandwidth starvation.

### 4.5 Janus: A Unified Distributed Training Framework for Sparse Mixture-of-Experts Models
- **Authors:** Juncai Liu, Jessie Hui Wang, Yimin Jiang
- **Year / Venue:** 2023 — ACM SIGCOMM 2023 (pp. 486–498)
- **URL:** https://arxiv.org/abs/2306.04628 (`UNVERIFIED` exact arXiv ID — SIGCOMM 2023 proceedings verified via `search_web`)
- **Summary:** Unifies data-centric (shipping tokens via all-to-all) and model-centric (fetching expert parameters) communication paradigms in distributed MoE training to minimize cross-node traffic across varying batch sizes and expert sizes.
- **Kernel-level difficulty exposed:** Dynamically choosing between shipping activations vs. fetching expert weights requires kernels able to overlap asynchronous parameter all-gather with local grouped GEMMs.

### 4.6 ExFlow: Exploiting Inter-Layer Expert Affinity for Accelerating Mixture-of-Experts Model Inference
- **Authors:** Jinghan Yao, Quentin Anthony, Aamir Shafi, Hari Subramoni, Dhabaleswar K. Panda
- **Year / Venue:** 2024 — `arXiv:2401.08383`
- **URL:** https://arxiv.org/abs/2401.08383
- **Summary:** Formulates expert placement as an integer program exploiting inter-layer expert co-activation affinity so tokens stay local across adjacent MoE layers, cutting all-to-all collectives from 2 down to 1 per layer without fine-tuning or accuracy loss.
- **Kernel-level difficulty exposed:** Context-coherent placement skips the post-layer combine all-to-all, requiring attention/norm kernels to process tokens in permuted expert-affinity order before final unpermutation.

### 4.7 Lazarus: Resilient and Elastic Training of Mixture-of-Experts Models
- **Authors:** Yongji Wu, Wenjie Qu, Xueshen Liu, Tianyang Tao, Yifan Qiao, Zhuang Wang, Wei Bai, Yuan Tian, Jiaheng Zhang, Z. Morley Mao, Matthew Lentz, Danyang Zhuo, Ion Stoica
- **Year / Venue:** 2024 — `arXiv:2407.04656`
- **URL:** https://arxiv.org/abs/2407.04656
- **Summary:** Enables fault-tolerant, elastic EP training on preemptible spot clusters via adaptive expert replication, a recovery-maximizing placement algorithm, and a flexible token dispatcher leaving zero idle GPUs after node failures. Achieves up to 5.7x training speedup over existing systems under frequent node failures.
- **Kernel-level difficulty exposed:** Asymmetric post-failure GPU topologies break power-of-two collective assumptions, requiring variable-rank flexible dispatch/combine kernels that dynamically reroute tokens away from dead peers.

### 4.8 DeepSeek EPLB, DualPipe, and DeepSeek-V3/R1 Production EP Serving (EP32 / EP320)
- **Authors:** DeepSeek-AI
- **Year / Venue:** Feb 2025 — Open-source releases (`EPLB`, `DualPipe`, `open-infra-index`)
- **URL:** https://github.com/deepseek-ai/EPLB | https://github.com/deepseek-ai/DualPipe
- **Summary:** Pairs hierarchical/global redundant-expert load balancing (EPLB, reducing load imbalance by up to 85% at ~2.4 GB overhead per replica rank), bidirectional pipeline overlap (DualPipe), and disaggregated prefill (EP32) / decode (EP320 across 40x8 H800 nodes, 1 unique routed expert per GPU + redundant hot replicas), sustaining ~73,700 input tok/s/node and ~14,800 output tok/s/node in production.
- **Kernel-level difficulty exposed:** At EP320 (1–2 local experts per GPU), local grouped GEMMs collapse to tiny per-GPU expert counts with high all-to-all fan-out, demanding pure-RDMA zero-SM-overhead overlap and live logical-to-physical replica routing inside dispatch kernels.

### 4.9 MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism
- **Authors:** Ruidong Zhu, Ziheng Jiang, Chao Jin, Peng Wu, Cesar A. Stuardo, Dongyang Wang, Xinlei Zhang, Huaping Zhou, Haoran Wei, Yang Cheng, Jianzhe Xiao, Xinyi Zhang, Lingjun Liu, Haibin Lin, Li-Wen Chang, Jianxi Ye, Xiao Yu, Xuanzhe Liu, Xin Jin, Xin Liu
- **Year / Venue:** 2025 — ACM SIGCOMM 2025, `arXiv:2504.02263`
- **URL:** https://arxiv.org/abs/2504.02263
- **Summary:** Physically disaggregates Attention and MoE FFN layers onto separate GPU pools (AFD) so memory-bound KV-cache attention and compute-hungry expert batches scale independently, linked by ping-pong micro-batch pipelining and a custom M2N communication library avoiding GPU-CPU copies. Delivers up to 1.90x higher per-GPU throughput than monolithic MoE serving baselines.
- **Kernel-level difficulty exposed:** Ping-pong micro-batching shrinks per-micro-batch token counts, making expert grouped GEMMs sensitive to small-$M$ launch overhead while demanding asynchronous zero-copy M2N RDMA gather/scatter kernels.

### 4.10 MoE Parallel Folding: Heterogeneous Parallelism Mappings for Efficient Large-Scale MoE Model Training with Megatron Core
- **Authors:** Dennis Liu, Zijie Yan, Xin Yao, Tong Liu, Vijay Korthikanti, Evan Wu, Shiqing Fan, Gao Deng, Hongxiao Bai, Jianbin Chang, Ashwath Aithal, Michael Andersch, Mohammad Shoeybi, Jiajie Yao, Chandler Zhou, David Wu, Xipeng Li, June Yang (NVIDIA)
- **Year / Venue:** 2025–2026 — `arXiv:2504.14960` (and `arXiv:2603.07685`)
- **URL:** https://arxiv.org/abs/2504.14960 | https://arxiv.org/abs/2603.07685
- **Summary:** Decouples 5D parallel layouts (TP/CP/DP/PP/EP) between attention and MoE layers in Megatron-Core with a flexible dropless/dropping token dispatcher, achieving up to 49.3% MFU on Mixtral-8x22B and 39.0% MFU on Qwen2-57B-A14B on H100 clusters.
- **Kernel-level difficulty exposed:** Folding mismatched attention and MoE meshes requires fusing cross-mesh AllGather/ReduceScatter/All-to-All token permutations cleanly without doubling activation memory.

### 4.11 Step-3 is Large yet Affordable: Model-System Co-Design for Cost-Effective Decoding
- **Authors:** StepFun
- **Year / Venue:** July 2025 — `arXiv:2507.19427`
- **URL:** https://arxiv.org/abs/2507.19427
- **Summary:** Co-designs a 321B-total / 38B-active multimodal MoE featuring Multi-Matrix Factorization Attention (MFA) and Attention-FFN Disaggregation (AFD) backed by the GPUDirect RDMA StepMesh bipartite communication library. Achieves up to 4,039 tokens/sec/GPU on Hopper GPUs under strict TPOT SLAs.
- **Kernel-level difficulty exposed:** Bipartite Attention-to-FFN RDMA communication requires ultra-low-latency direct-to-HBM token landing buffers that feed directly into grouped MoE GEMMs without extra layout conversion passes.

### 4.12 Elastic EP Serving: ElasticMoE (2025) & FastEEP (2026)
- **Authors:** Gursimran Singh, Timothy Yu, Haley Li, Cheng Chen, Hanieh Sadri, Qintao Zhang, Yu Zhang, Ying Xiong, Yong Zhang, Zhenan Fan (`ElasticMoE`); Yunfei Feng, Jingkai He, Shiqi Liu, Cheng Zhang, Dong Du, Erhu Feng (`FastEEP`)
- **Year / Venue:** Oct 2025 (`arXiv:2510.02613`) & Oct 2026 (`arXiv:2610.18451`)
- **URL:** https://arxiv.org/abs/2510.02613 | https://arxiv.org/abs/2610.18451
- **Summary:** Eliminate full-instance restarts when scaling wide-EP MoE serving deployments: ElasticMoE decouples execution from HBM via zero-copy virtual-memory expert migration, while FastEEP performs intra-instance elastic scaling with partial state reuse, scaling 4.5x–11.7x faster than vLLM reconfiguration.
- **Kernel-level difficulty exposed:** Live EP rescaling mutates expert-to-rank ownership tables and CUDA-graph memory addresses mid-flight, requiring virtual-memory-safe indirect pointers inside persistent MoE and RDMA kernels.

---

## 5. Correctness, Numerical Stability, Races, and Testing

### 5.1 Defeating Nondeterminism in LLM Inference
- **Authors:** Horace He and Thinking Machines Lab
- **Year / Venue:** Sep 2025 — Thinking Machines Lab Blog
- **URL:** https://thinkingmachines.ai/connectionism/defeating-nondeterminism-in-llm-inference/
- **Summary:** Proves that temperature=0 inference nondeterminism stems primarily from lack of **batch invariance**—kernels dynamically change reduction trees and tile/split-K schedules based on server batch size—rather than concurrency alone. Introduces `batch_invariant_ops` (fixed reduction trees for RMSNorm, GEMM, Attention) and highlights how MoE routers amplify tiny logit perturbations into discrete expert flips.
- **Kernel-level difficulty exposed:** Enforcing batch invariance in grouped MoE GEMMs forbids batch-size-adaptive split-K and dynamic tile shapes, trading away SM occupancy at small-to-medium $M_e$.

### 5.2 Towards Deterministic Inference in SGLang and Reproducible RL Training
- **Authors:** LMSYS / SGLang Team
- **Year / Venue:** Sep 2025 — LMSYS Blog
- **URL:** https://lmsys.org/blog/2025-09-22-sglang-deterministic/
- **Summary:** Integrates `--enable-deterministic-inference` into SGLang while preserving CUDA graphs, chunked prefill, radix cache, and seeded non-greedy sampling, achieving 100% reproducible RL rollouts (with `slime`) and bit-identical outputs between unpaged and host-backed Paged Experts across BF16, FP8, and INT8.
- **Kernel-level difficulty exposed:** Guaranteeing bit-identical results across paged vs. unpaged MoE execution and across arbitrary chunked-prefill batch splits requires strictly fixed accumulation order in both grouped GEMM and combine epilogues.

### 5.3 Pretraining Large Language Models with NVFP4 & Four Over Six (4/6) Adaptive Block Scaling
- **Authors:** NVIDIA (`arXiv:2509.25149`); Jack Cook et al. (`arXiv:2512.02010`)
- **Year / Venue:** Sep 2025 & Dec 2025 — `arXiv:2509.25149`, `arXiv:2512.02010`
- **URL:** https://arxiv.org/abs/2509.25149 | https://arxiv.org/abs/2512.02010
- **Summary:** NVIDIA validates full 12B/10T-token Blackwell NVFP4 pretraining matching FP8/BF16 via Random Hadamard Transforms (RHT), 2D block scaling, stochastic gradient rounding, and keeping ~15% sensitive layers in higher precision; Cook et al. introduce adaptive 4/6 block scaling to fix non-uniform FP4 step-size quantization error near block maxima.
- **Kernel-level difficulty exposed:** Fusing RHT + adaptive 4/6 block-scale selection + stochastic rounding directly into MoE activation epilogues puts heavy pressure on registers, SFU throughput, and RNG state reproducibility.

### 5.4 Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers (Rollout Routing Replay / R3)
- **Authors:** Wenhan Ma, Hailin Zhang, Liang Zhao, Yifan Song, Yudong Wang, Zhifang Sui, Fuli Luo
- **Year / Venue:** Oct 2025 — `arXiv:2510.11370`
- **URL:** https://arxiv.org/abs/2510.11370
- **Summary:** Shows that tiny kernel/precision differences between inference engines (e.g., SGLang) and training engines flip ~10% of router decisions and affect 94% of tokens across layers—causing baseline GRPO on Qwen3-30B-A3B to peak at 31.80 SWE-bench Verified Pass@1 (step 70) and collapse by step 90. Caching rollout top-$k$ routing masks and replaying them in training (R3) incurs no speed penalty, reaches 38.60 Pass@1 (step 160), and prevents collapse.
- **Kernel-level difficulty exposed:** Training MoE forward/backward kernels must accept externally forced routing index masks while still computing exact gradients through the live gating weights, decoupling mask selection from score differentiation.

### 5.5 QUADS: Stabilizing NVFP4 Reinforcement Learning for MoE via QUantization-error Alignment across Dual Sides
- **Authors:** Zhengyang Zhuge, Hao Yu, Xin Wang, Zheng Li, Yizhong Cao, Dayiheng Liu, Jianwei Zhang
- **Year / Venue:** July 2026 — `arXiv:2607.15810`
- **URL:** https://arxiv.org/abs/2607.15810
- **Summary:** Tackles severe router oscillation and divergence when deploying 4-bit NVFP4 MoE inference engines inside RL training loops by aligning quantization errors across rollout and training sides.
- **Kernel-level difficulty exposed:** Requires bit-consistent block-quantization rounding rules and identical scale-factor layouts between inference-optimized Blackwell FP4 kernels and training-side autograd kernels.

### 5.6 MoE Pretraining: Parallelism Layout Changes the Model, Not Quality
- **Authors:** Esther Xin
- **Year / Venue:** Nov 2026 — `arXiv:2611.15271`
- **URL:** https://arxiv.org/abs/2611.15271
- **Summary:** Demonstrates that changing EP/TP/DP cluster topology with identical seeds, data order, and hyperparameters alters floating-point reduction trees by $10^{-7}$–$10^{-4}$, flipping razor-thin near-ties in fine-grained routers. Although final perplexity matches, >90% of routing decisions diverge by the end of training (~80% as much drift as using a completely new random seed).
- **Kernel-level difficulty exposed:** Bitwise reproducibility across EP/TP layouts requires topology-invariant reduction trees and deterministic tie-breaking in `topk` kernels (e.g., canonical lowest-expert-ID fallback), which standard PyTorch/CUDA `topk` does not guarantee.

### 5.7 Production MoE Kernel Race, Precision, and Layout Bug Reports (DeepGEMM, DeepEP, vLLM)
- **Authors:** DeepSeek-AI, vLLM, and SGLang Engineering Communities
- **Year / Venue:** 2025–2026 — GitHub Engineering Trackers (DeepGEMM Issue #365, DeepEP Deterministic Hybrid Dispatch, vLLM Issue #50332)
- **URL:** https://github.com/deepseek-ai/DeepGEMM | https://github.com/deepseek-ai/DeepEP | https://github.com/vllm-project/vllm
- **Summary:** Documents real-world failure modes in production MoE kernels: (1) DeepGEMM #365 traced nondeterminism in `k_grouped_fp8_gemm_nt_contiguous` to a PTX-level race inside `sm90_fp8_gemm_1d1d` triggered only when token counts exactly aligned with block sizes alongside all-zero scale channels; (2) DeepEP combine/dispatch `atomicAdd` races motivating deterministic prefix-sum hybrid dispatch; (3) DeepEP `ElasticBuffer` (`do_expand`) layout mismatches crashing DeepGEMM TMA setup on odd shapes; and (4) vLLM #50332 where Blackwell `sm_120`/`sm_121` E8M0 scale accuracy regressions were denylisted for dense layers but silently bypassed `fused_moe`.
- **Kernel-level difficulty exposed:** Standard random-Gaussian unit tests miss MoE kernel bugs completely—effective testing requires adversarial shape sweeps (0-token experts, exact `BLOCK_M` multiples, odd `M/N/K`), degenerate scale channels (zeros/subnormals), multi-run bitwise invariance checks, and `compute-sanitizer --tool racecheck/synccheck`.

---

## (a) The 10 Hardest Open Kernel Problems in MoE Today

| # | Open Kernel Problem | Obvious Implementation | Best Known Implementation | Performance / Efficiency Gap | Binding Hardware Limit | Reproducible on 1 GPU? |
|---|---|---|---|---|---|---|
| 1 | **Batch-1 to small-batch decode for fine-grained MoE** (e.g., 256 experts, top-8, small $d_{\text{ff}}$) | Separate launches for gate, permute, per-expert cuBLAS/Triton GEMM1, SwiGLU, GEMM2, unpermute | Persistent warp-specialized per-layer megakernel with N-sharding, TMA prefetch, and I-cache warming warps (LMSYS Muse Spark Open, MPK, FlashInfer SM100) | ~2x–3x latency (e.g., 517 -> 1,109 tok/s; HBM BW util ~35–50% -> ~78%), still ~15–25% below HBM roof | HBM bandwidth, kernel launch/drain bubbles, SM under-occupancy at tiny $M$, L1 I-cache misses | **Yes** (multi-GPU only adds NVLink all-gather) |
| 2 | **Heavily skewed grouped GEMM without padding waste or tail stragglers** | Pad all experts to $\max_e M_e$ or static `BLOCK_M=128` grid | Contiguous/masked M-grouped GEMM with persistent dynamic tile scheduler + tile-aware token rounding (DeepGEMM, SonicMoE, CUTLASS) | 1.3x–2.5x under realistic Zipf/modality skew; hot-expert tail waves leave >30% SMs idle | SM wave quantization, work-stealing/split-K sync overhead vs. Tensor Core throughput | **Yes** |
| 3 | **Device-driven dynamic expert shapes inside static CUDA Graphs** | Host-device sync (`cudaStreamSynchronize`) to read token counts (breaks graphs) or worst-case padded static shapes | DeepGEMM masked M-grouped GEMM (early-exiting CTAs reading device `masked_m[e]`), FlashInfer CUDA-graph persistent schedulers | 1.4x–3x when active expert counts fluctuate sharply; empty CTAs still burn scheduler cycles and unbalance waves | CTA launch/exit latency, grid scheduler stalls, TMA descriptor indirection limits | **Yes** |
| 4 | **Block-scaled FP8 / NVFP4 / MXFP4 MoE with fused quantize–SwiGLU–requantize & high-precision accumulation** | Separate BF16<->FP4 quantize kernels + unpromoted Tensor Core GEMM + BF16 intermediate SwiGLU | DeepGEMM two-level WGMMA-to-CUDA-core FP32 promotion (Hopper 14-bit fix) + FlashInfer/CUTLASS Blackwell NVFP4/MXFP4 fused SwiGLU-requant + 4/6 adaptive scaling | 1.5x–2.5x intermediate activation BW overhead; 15–30% TFLOPS lost to epilogue scale swizzling & FP32 promotion | Register file pressure (FP32 accum + scales), CUDA-core/SFU promotion throughput vs. Tensor Cores | **Yes** (Hopper for FP8 WGMMA; Blackwell for native FP4; A100/T4 for W4A16) |
| 5 | **Zero-copy permutation-free dispatch/combine without `atomicAdd` contention** | `argsort` + full activation gather-copy -> GEMMs -> `atomicAdd` scatter-reduce | ScatterMoE `ParallelLinear` fused gather/scatter + SonicMoE backward activation savings (-45% mem) + token-centric gather-combine | 1.3x–2.0x activation memory footprint; 1.2x–1.6x latency penalty from L2 atomic contention at high $k$ (e.g., top-8) | HBM bandwidth, L2 atomic throughput, uncoalesced indirect global loads | **Yes** |
| 6 | **Heterogeneous-width & zero/copy/constant-bypass MoE (HMoE, MoE++, variable-rank MoLoRA)** | Separate kernel launch per width/rank bucket, or zero-pad all experts to $\max(d_{\text{ff}})$ / $\max(r)$ | Bucketed segmented gather-matmul-scatter (Punica/S-LoRA) + separate bypass paths (MoE++) | 2x–5x vs. ideal roofline when mixing widths ($512..4096$), ranks ($4..64$), and zero/copy ops in one layer | Warp/CTA divergence, heterogeneous shared-memory tile sizing, multi-launch bubbles | **Yes** |
| 7 | **Million-expert product-key / ultra-sparse memory retrieval & rank-1 FFN fusion (PEER / UltraMemV2)** | `index_select` / `embedding_bag` materializing $T \cdot k$ weight vectors in HBM + batched dot products | Custom fused product-key top-$k$ + coalesced vector gather + register-resident dot/GLU reduction | 3x–10x below HBM peak due to uncoalesced random 1D gathers, low arithmetic intensity ($<2$ FLOPs/byte), and duplicate hot-expert loads | Random-access HBM latency, L2 cache thrashing, TLB misses, memory-channel conflicts | **Yes** |
| 8 | **Bitwise-deterministic, batch-invariant MoE routing + grouped GEMM + combine** | Standard adaptive-tile / split-K grouped GEMM + non-deterministic `topk` + `atomicAdd` combine | Batch-invariant fixed-reduction-tree GEMMs (`batch_invariant_ops`, SGLang `--enable-deterministic-inference`), canonical-index tie-breaking, deterministic gather-combine | 1.3x–2.2x slowdown vs. nondeterministic kernels (worst at small/medium batches where disabling split-K starves SMs) | SM occupancy under rigid reduction trees + extra combine passes to avoid floating-point atomics | **Yes** |
| 9 | **Tile-level overlap of inter-GPU All-to-All with expert GEMMs (Comet / DeepEP / FlashDMoE / Triton-distributed)** | Bulk-synchronous NCCL `all_to_all` -> grouped GEMM -> `all_to_all` (up to 47% comm overhead) | Single persistent kernel fusing one-sided NVSHMEM/RDMA puts with warp-specialized GEMM consumers (FlashDMoE, DeepEP low-latency, Comet, Triton-distributed) | 1.5x–2.5x on multi-node RDMA (1.2x–1.6x intra-node NVLink) from SM partitioning overhead, polling, and skew stragglers | Inter-node RDMA NIC BW/latency, NVLink injection rate, SM partitioning between comm and compute | **No** (needs multi-GPU NVLink / multi-node RDMA; 1 GPU can only mock via HBM ring buffers) |
| 10 | **Async PCIe/NVMe expert streaming overlapped with GPU compute & CPU AMX deferral (consumer offloading)** | Reactive `cudaMemcpy` stalling GPU on every cache miss | Multi-batch I/O-compute pipelines (MoE-Lightning CGOPipe, Klotski), mixed-precision miss swap (HOBBIT), proactive stride prefetch (ProMoE), hybrid CPU AMX deferral (KTransformers) | 2x–8x vs. on-GPU HBM; 1.5x–3x below PCIe Gen4/5 ceiling due to unpredictable decode misses and host-GPU sync jitter | PCIe / NVMe link bandwidth, DMA copy-engine contention, host-device sync latency | **Yes** (inherently a 1-GPU + host CPU/SSD problem) |

---

## (b) 8 Proposed Single-GPU MoE Kernel Benchmark Problems for LLM Coding Agents

Each benchmark below is scaled to **1 GPU**, targets **kernel engineering rather than math**, includes a **structural twist preventing verbatim recall** of vLLM `fused_moe` / DeepGEMM / CUTLASS examples, provides a **precise checkable oracle**, a **correct naive PyTorch starting version**, and explicit **hardware requirements**.

---

### Benchmark 1: `det_group_moe` — Bitwise Batch-Invariant Group-Limited Router + Skew-Resilient SwiGLU MoE
- **Hardware:** **Works on T4 (FP16) and A100 (BF16)** (also scales to Hopper/Blackwell).
- **Problem scale (1 GPU):** $E=64$ experts organized into $G=8$ groups of 8, top-$g=2$ groups, top-$k=4$ experts/token, $D=2048$, $d_{\text{ff}}=1024$, $T \in \{1, 17, 128, 2048\}$ with adversarial Zipf-skewed routing (2 hot experts receive ~40% of tokens).
- **Anti-recall twist:** Combines DeepSeek-V3's **aux-loss-free bias + 2-stage group-limited routing with canonical lowest-expert-ID tie-breaking** (and decoupled unbiased combination weights) with a **strict bitwise batch-invariance constraint** across $T$: running any 16 probe tokens alone must produce **0-ULP bit-identical** outputs to running those same 16 tokens embedded inside a shuffled 2048-token batch. Standard split-K grouped GEMMs and `atomicAdd` combines fail immediately.
- **Oracle:**
  1. *Accuracy vs. FP32 reference:* `rel_L2 <= 1.5e-3`, `max_abs <= 1.5e-2` (BF16) / `1e-2` (FP16).
  2. *Bitwise batch invariance:* `torch.equal(out_probe_alone, out_batched[probe_idx]) == True` across 5 random batch sizes and permutations.
  3. *Tie-breaking stress test:* Inject exact duplicate router logits across groups/experts and verify exact routing match against canonical lowest-ID FP32 oracle.
- **Naive starting version (PyTorch):**
```python
def det_group_moe_naive(x, router_w, bias, w13, w2, G=8, top_g=2, top_k=4):
    # x: [T, D] bf16, router_w: [E, D] fp32, bias: [E] fp32
    # w13: [E, 2*d_ff, D] bf16, w2: [E, D, d_ff] bf16
    T, D = x.shape
    E = router_w.shape[0]
    eg = E // G
    scores = torch.sigmoid(x.float() @ router_w.T)          # [T, E] fp32
    biased = scores + bias                                   # [T, E]
    # Canonical lowest-ID tie-breaking via tiny stable rank offset or stable argsort
    g_scores = biased.view(T, G, eg)
    g_top2 = torch.topk(g_scores, k=2, dim=-1).values.sum(dim=-1)  # [T, G]
    # Stable sort descending for canonical lowest-group-ID ties
    g_idx = torch.argsort(g_top2, dim=-1, descending=True, stable=True)[:, :top_g]
    g_mask = torch.zeros((T, G), dtype=torch.bool, device=x.device)
    g_mask.scatter_(1, g_idx, True)
    masked_b = biased.masked_fill(~g_mask.repeat_interleave(eg, dim=1), float("-inf"))
    e_idx = torch.argsort(masked_b, dim=-1, descending=True, stable=True)[:, :top_k]
    w_sel = scores.gather(1, e_idx)
    w_sel = w_sel / (w_sel.sum(dim=-1, keepdim=True) + 1e-20)

    out = torch.zeros((T, D), dtype=torch.float32, device=x.device)
    for t in range(T):
        acc = torch.zeros(D, dtype=torch.float32, device=x.device)
        for j in range(top_k):
            e = e_idx[t, j].item()
            h = (x[t:t+1].float() @ w13[e].float().T).squeeze(0)
            gate, up = h.chunk(2, dim=-1)
            mid = (torch.nn.functional.silu(gate) * up).to(x.dtype).float()
            acc += w_sel[t, j] * (mid @ w2[e].float().T)
        out[t] = acc
    return out.to(x.dtype)
```

---

### Benchmark 2: `hetero_moe_plus` — Heterogeneous-Width + Zero/Copy/Constant-Bypass + Shared-Expert Fused MoE
- **Hardware:** **Works on T4 (FP16) and A100 (BF16)** (also scales to Hopper/Blackwell).
- **Problem scale (1 GPU):** $T \in \{16, 256, 2048\}$, $D=2048$, top-$k=4$, 1 always-on shared expert ($d_{\text{ff}}=1024$) + 44 routed experts spanning 4 heterogeneous classes in one flat expert table: 4 zero/copy/constant-vector experts (IDs `0..3`: 1 zero, 1 copy, 2 learned constant vectors $c_e \in \mathbb{R}^D$), 16 narrow FFNs ($d_{\text{ff}}=512$), 16 medium FFNs ($d_{\text{ff}}=1536$), and 8 wide FFNs ($d_{\text{ff}}=4096$).
- **Anti-recall twist:** Single routing table mixes non-GEMM bypass experts (zero/copy/constant) with 3 incompatible FFN widths plus a gated shared expert. Off-the-shelf uniform-$N$ grouped GEMMs either fail or waste up to 8x FLOPs padding narrow experts to 4096.
- **Oracle:** FP32 PyTorch reference; BF16/FP16 tolerance `rel_L2 <= 2e-3`, `max_abs <= 1.5e-2` across uniform, heavy-bypass (60% zero/copy/constant), and heavy-wide routing regimes.
- **Naive starting version (PyTorch):**
```python
def hetero_moe_plus_naive(x, e_idx, e_w, expert_meta, const_vecs,
                          w13_list, w2_list, w13_shared, w2_shared, shared_gate):
    # expert_meta[e] -> ("zero"|"copy"|"const"|"ffn", local_id)
    T, D = x.shape
    out = torch.zeros((T, D), dtype=torch.float32, device=x.device)
    # Shared expert with sigmoid gate
    sh = x.float() @ w13_shared.float().T
    sg, su = sh.chunk(2, dim=-1)
    sh_out = (torch.nn.functional.silu(sg) * su) @ w2_shared.float().T
    out += torch.sigmoid(x.float() @ shared_gate.float()) * sh_out

    for e, (kind, lid) in enumerate(expert_meta):
        tok_pos, slot_pos = (e_idx == e).nonzero(as_tuple=True)
        if tok_pos.numel() == 0:
            continue
        w = e_w[tok_pos, slot_pos].float().unsqueeze(-1)
        if kind == "zero":
            continue
        elif kind == "copy":
            y = x[tok_pos].float()
        elif kind == "const":
            y = const_vecs[lid].float().unsqueeze(0).expand(tok_pos.numel(), -1)
        else:
            h = x[tok_pos].float() @ w13_list[lid].float().T
            g, u = h.chunk(2, dim=-1)
            y = (torch.nn.functional.silu(g) * u) @ w2_list[lid].float().T
        out.index_add_(0, tok_pos, w * y)
    return out.to(x.dtype)
```

---

### Benchmark 3: `masked_graph_moe` — CUDA-Graph-Captured Device-Masked Fused 2-GEMM MoE (Zero Intermediate Materialization)
- **Hardware:** **Works on A100 (BF16) and T4 (FP16)**; **Hopper/Blackwell** unlocks TMA + WGMMA peak speed.
- **Problem scale (1 GPU):** $E=128$ experts, worst-case preallocated padded dispatch buffer `x_pad: [E, M_max=128, D=2048]` (so up to 16,384 padded slots, while actual active tokens `active_counts.sum()` varies dynamically from 8 to 4096 inside CUDA Graph replay), $d_{\text{ff}}=1024$.
- **Anti-recall twist:** Unlike DeepGEMM's single masked GEMM, this problem must execute the **entire 2-layer SwiGLU FFN (`W13 -> SwiGLU -> W2 * alpha[e]`) inside a captured `torch.cuda.CUDAGraph`** reading only GPU-resident `active_counts[E]` (zero host syncs), without writing the giant `[E, M_max, d_ff]` intermediate tensor to HBM (must keep the intermediate tile in SRAM/registers or compact dynamic scratchpad bounded to $\le 32$ MB), and must zero/leave untouched inactive tail slots (`m >= active_counts[e]`).
- **Oracle:**
  1. *Accuracy:* Exact FP32 reference for all active rows `m < active_counts[e]` (`rel_L2 <= 2e-3`, `max_abs <= 1.5e-2`).
  2. *CUDA-Graph test:* Capture once on dummy `active_counts`, then replay 5 times with mutated GPU-side `active_counts` (including 90% empty experts, single hot expert at `M_max`, and all-zero `active_counts`) verifying zero capture/replay errors and bit-clean output bounds.
  3. *Peak workspace memory check:* `torch.cuda.max_memory_allocated()` delta during replay must be $\le 32$ MB.
- **Naive starting version (PyTorch, graph-safe but slow/padded):**
```python
def masked_graph_moe_naive(x_pad, active_counts, w13, w2, alpha):
    # x_pad: [E, M_max, D], active_counts: [E] int32, alpha: [E] fp32
    E, M_max, D = x_pad.shape
    row_ids = torch.arange(M_max, device=x_pad.device).unsqueeze(0)   # [1, M_max]
    mask = (row_ids < active_counts.unsqueeze(1)).unsqueeze(-1)       # [E, M_max, 1]
    h = torch.bmm(x_pad.float(), w13.float().transpose(1, 2))         # [E, M_max, 2*d_ff]
    g, u = h.chunk(2, dim=-1)
    mid = torch.nn.functional.silu(g) * u
    y = torch.bmm(mid, w2.float().transpose(1, 2)) * alpha.view(E, 1, 1)
    return torch.where(mask, y, torch.zeros_like(y)).to(x_pad.dtype)
```

---

### Benchmark 4: `rht_fp4_moe` — Fused Walsh-Hadamard + Adaptive 4/6 Block-16 NVFP4 (or W4A16) MoE
- **Hardware:** **Primary track needs Blackwell (`sm_100` / `sm_120`)** for native E2M1 NVFP4 Tensor Cores; **Portable A100/T4 track** runs the identical WHT + adaptive group-16 asymmetric INT4 weight dequantization + SwiGLU fusion.
- **Problem scale (1 GPU):** $E=64$, top-$k=6$, $T \in \{16, 512, 2048\}$, $D=2048$, $d_{\text{ff}}=1024$. Weights are pre-transformed by block-16 Walsh-Hadamard ($H_{16}/\sqrt{16}$) and stored in NVFP4 (`uint8` packed E2M1 + `float8_e4m3fn` block-16 scales).
- **Anti-recall twist:** Fuses **online block-16 Walsh-Hadamard Transform (WHT)** on incoming BF16 activations + **Four Over Six (4/6) adaptive block-16 scale selection** (evaluating MSE under scale ceiling `4.0` vs. `6.0` per 16-element block) directly before GEMM1, and fuses **SwiGLU + block-16 WHT + 4/6 requantization** between GEMM1 and GEMM2 without spilling BF16 intermediates to HBM. No existing public MoE kernel fuses WHT + 4/6 selection + MoE SwiGLU.
- **Oracle:** Exact deterministic FP32-emulated WHT + 4/6 quantize/dequantize reference (tie-break: if `mse4 < mse6` choose ceiling `4.0`, else `6.0`; round-to-nearest-even to E2M1 `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` and `float8_e4m3fn` scales).
  - *Error bound vs. exact quantized FP32 oracle:* `rel_L2 <= 1.5e-3`, `max_abs <= 1.5e-2`.
  - *Error bound vs. unquantized FP32 reference (sanity):* `rel_L2 <= 4e-2`.
- **Naive starting version (PyTorch):**
```python
FP4_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])

def wht16(x):
    # Apply orthonormal 16x16 Walsh-Hadamard transform along last dim in blocks of 16
    orig = x.shape
    y = x.float().view(*orig[:-1], -1, 16)
    for s in (1, 2, 4, 8):
        y = y.view(*y.shape[:-1], 16 // (2 * s), 2, s)
        a, b = y[..., 0, :], y[..., 1, :]
        y = torch.stack([a + b, a - b], dim=-2).reshape(*orig[:-1], -1, 16)
    return (y * 0.25).view(orig)

def quant_dequant_4over6(x):
    grid = FP4_GRID.to(x.device)
    xb = x.float().view(-1, 16)
    amax = xb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    def eval_ceil(c):
        s = (amax / c).to(torch.float8_e4m3fn).float().clamp(min=1e-12)
        v = xb / s
        sgn = v.sign()
        idx = (v.abs().unsqueeze(-1) - grid).abs().argmin(dim=-1)
        q = sgn * grid[idx] * s
        mse = (xb - q).pow(2).mean(dim=-1, keepdim=True)
        return q, mse
    q4, m4 = eval_ceil(4.0)
    q6, m6 = eval_ceil(6.0)
    return torch.where(m4 < m6, q4, q6).view_as(x)

def rht_fp4_moe_naive(x, e_idx, e_w, w13_dq, w2_dq):
    # w13_dq, w2_dq are FP32 dequantized versions of the pre-WHT NVFP4 weights
    T, D = x.shape
    out = torch.zeros((T, D), dtype=torch.float32, device=x.device)
    x_q = quant_dequant_4over6(wht16(x))
    for e in range(w13_dq.shape[0]):
        tok_pos, slot_pos = (e_idx == e).nonzero(as_tuple=True)
        if tok_pos.numel() == 0: continue
        h = x_q[tok_pos] @ w13_dq[e].T
        g, u = h.chunk(2, dim=-1)
        mid_q = quant_dequant_4over6(wht16(torch.nn.functional.silu(g) * u))
        y = mid_q @ w2_dq[e].T
        out.index_add_(0, tok_pos, e_w[tok_pos, slot_pos].float().unsqueeze(-1) * y)
    return out.to(x.dtype)
```

---

### Benchmark 5: `fp8_2lvl_moe` — Fine-Grained Block-Scaled FP8 Grouped MoE with Adversarial K-Cancellation & Race-Free Promotion
- **Hardware:** **Needs Hopper (`sm_90a`) or Blackwell (`sm_100`)** (specifically targets Hopper's 14-bit FP8 WGMMA accumulation behavior and TMA pipelines).
- **Problem scale (1 GPU):** $E=32$ experts, $K=7168$, $N=4096$, contiguous token layout `[M_total=4096, K]` with `1x128` activation scales and `128x128` weight scales (`float8_e4m3fn` data + `float32` scales).
- **Anti-recall twist:** Uses **adversarial mixed-magnitude K-cancellation inputs** (alternating $+10^2$ and $-10^2$ blocks across $K=7168$ with small $O(1)$ residual signal) PLUS **exact `BLOCK_M=128`-aligned expert counts and sporadic all-zero scale blocks** (directly modeled on DeepSeek-V3's 14-bit WGMMA discovery and DeepGEMM Issue #365). Unpromoted FP8 Tensor Core accumulation fails the numerical error bound by >10x, and racy WGMMA/TMA loops fail the multi-run determinism check.
- **Oracle:**
  1. *High-precision reference:* Block-dequantized FP64/FP32 matmul per expert.
  2. *Error bound:* `rel_L2 <= 1.5e-3` and `max_abs <= 1e-2` on both Gaussian and adversarial cancellation suites.
  3. *Race check:* 10 consecutive runs on identical inputs must be **bitwise identical** (`0` diffs), plus clean pass under `compute-sanitizer --tool racecheck`.
- **Naive starting version (PyTorch):**
```python
def fp8_2lvl_moe_naive(x_fp8, x_scale, w_fp8, w_scale, m_offsets):
    # x_fp8: [M_tot, K] fp8_e4m3fn, x_scale: [M_tot, K//128] fp32
    # w_fp8: [E, N, K] fp8_e4m3fn, w_scale: [E, N//128, K//128] fp32
    # m_offsets: [E+1] int32 CSR boundaries
    M_tot, K = x_fp8.shape
    E, N, _ = w_fp8.shape
    out = torch.empty((M_tot, N), dtype=torch.bfloat16, device=x_fp8.device)
    x_blk = x_fp8.float().view(M_tot, K // 128, 128) * x_scale.unsqueeze(-1)
    x_f32 = x_blk.view(M_tot, K)
    for e in range(E):
        s, t = m_offsets[e].item(), m_offsets[e + 1].item()
        if s == t: continue
        w_blk = w_fp8[e].float().view(N // 128, 128, K // 128, 128)
        w_f32 = (w_blk * w_scale[e].view(N // 128, 1, K // 128, 1)).view(N, K)
        out[s:t] = (x_f32[s:t] @ w_f32.T).to(torch.bfloat16)
    return out
```

---

### Benchmark 6: `peer_million_moe` — Product-Key Retrieved Million-Expert Rank-1 SwiGLU with Cross-Token Deduplication
- **Hardware:** **Works on T4 (FP16, scaled to $N=262{,}144, D=512$) and A100/H100/B200 (BF16, full $N=1{,}048{,}576, D=1024$)**.
- **Problem scale (1 GPU):** $N = C^2 = 1024^2 = 1{,}048{,}576$ rank-1 gated SwiGLU micro-experts ($u_e, g_e, v_e \in \mathbb{R}^{D}$, stored interleaved or planar), $H=8$ product-key heads, top-$k=16$ micro-experts per head (128 experts/token), $T \in \{1, 64, 1024\}$ with Power-Law Zipfian key reuse across tokens.
- **Anti-recall twist:** Extends PEER from linear GELU to **gated rank-1 SwiGLU** (`silu(x·g_e) * (x·u_e) * v_e`) fused directly with **2D Cartesian product-key top-$k$ merge** and **cross-token hot-expert deduplication** (exploiting Zipfian collisions across the batch so hot micro-experts are loaded from HBM once rather than $T$ times).
- **Oracle:** Exact FP32 PyTorch product-key top-$k$ (canonical tie-break on smallest flat ID `r * C + c`) + gated rank-1 SwiGLU; BF16/FP16 tolerance `rel_L2 <= 1.5e-3`, `max_abs <= 1e-2`.
- **Naive starting version (PyTorch):**
```python
def peer_million_moe_naive(x, q_proj, k1, k2, U, G_w, V, H=8, top_k=16):
    # x: [T, D], q_proj: [H, 2*d_k, D], k1,k2: [H, C, d_k], U,G_w,V: [C*C, D]
    T, D = x.shape
    C, d_k = k1.shape[1], k1.shape[2]
    out = torch.zeros((T, D), dtype=torch.float32, device=x.device)
    for h in range(H):
        q = x.float() @ q_proj[h].float().T                 # [T, 2*d_k]
        q1, q2 = q.chunk(2, dim=-1)
        s1, i1 = torch.topk(q1 @ k1[h].float().T, k=top_k, dim=-1)  # [T, k]
        s2, i2 = torch.topk(q2 @ k2[h].float().T, k=top_k, dim=-1)  # [T, k]
        cand_s = (s1.unsqueeze(2) + s2.unsqueeze(1)).reshape(T, top_k * top_k)
        cand_id = (i1.unsqueeze(2) * C + i2.unsqueeze(1)).reshape(T, top_k * top_k)
        top_s, sel = torch.topk(cand_s, k=top_k, dim=-1)
        e_ids = cand_id.gather(1, sel)                      # [T, top_k]
        w = torch.softmax(top_s, dim=-1)                    # [T, top_k]
        # Naive uncoalesced gather: [T, top_k, D]
        u_e = U[e_ids].float()
        g_e = G_w[e_ids].float()
        v_e = V[e_ids].float()
        xf = x.float().unsqueeze(1)
        act = torch.nn.functional.silu((xf * g_e).sum(-1)) * (xf * u_e).sum(-1)
        out += ((w * act).unsqueeze(-1) * v_e).sum(dim=1)
    return out.to(x.dtype)
```

---

### Benchmark 7: `molora_fused_proj` — Per-Token Paged Multi-Rank MoLoRA Fused with Dense Base Projection
- **Hardware:** **Works on T4 (FP16) and A100 (BF16)** (also scales to Hopper/Blackwell).
- **Problem scale (1 GPU):** $T \in \{32, 512, 2048\}$ tokens, $D_{\text{in}}=4096$, $D_{\text{out}}=4096$, dense base weight $W_{\text{base}} \in \mathbb{R}^{D_{\text{out}} \times D_{\text{in}}}$, pool of $A=64$ LoRA adapters with **heterogeneous ranks** $r_a \in \{4, 8, 16, 32, 64\}$ stored in a **unified non-contiguous paged pool** (page size = 4 rank-slices, indexed via `page_table[a, p]`), routed **per token** to top-$k=2$ adapters with learned scaling weights.
- **Anti-recall twist:** Unifies per-token MoLoRA routing, S-LoRA unified paging, heterogeneous ranks, and **single-pass fusion with the dense base GEMM $W_{\text{base}} x$** (so `x` is read once and `y` written once). Cannot use standard Punica/S-LoRA kernels (which assume 1 adapter per sequence and separate base GEMM).
- **Oracle:** FP32 PyTorch reference reassembling paged $A_a, B_a$ per adapter; BF16/FP16 tolerance `rel_L2 <= 1.5e-3`, `max_abs <= 1e-2`, verified on shuffled page tables and skewed rank mixes.
- **Naive starting version (PyTorch):**
```python
def molora_fused_proj_naive(x, w_base, a_idx, a_w, ranks, page_table,
                            A_pool, B_pool, page_size=4):
    # A_pool: [num_pages, page_size, D_in], B_pool: [num_pages, D_out, page_size]
    # a_idx: [T, k] int32, a_w: [T, k] fp32, ranks: [num_adapters] int32
    T, D_in = x.shape
    out = x.float() @ w_base.float().T
    for a in range(ranks.shape[0]):
        tok_pos, slot_pos = (a_idx == a).nonzero(as_tuple=True)
        if tok_pos.numel() == 0: continue
        r = ranks[a].item()
        n_pages = r // page_size
        pages = page_table[a, :n_pages]
        A_mat = A_pool[pages].float().reshape(r, D_in)                # [r, D_in]
        B_mat = B_pool[pages].float().permute(1, 0, 2).reshape(-1, r) # [D_out, r]
        delta = (x[tok_pos].float() @ A_mat.T) @ B_mat.T
        out.index_add_(0, tok_pos, a_w[tok_pos, slot_pos].unsqueeze(-1) * delta)
    return out.to(x.dtype)
```

---

### Benchmark 8: `decode_moe_megakernel` — Single-Launch 4-Layer Persistent Decode Megakernel with MoD Skip + Fine-Grained MoE
- **Hardware:** **Needs Hopper (`sm_90a`) or Blackwell (`sm_100`)** for TMA + warp-group specialization + cluster barriers at peak bandwidth (an A100 cooperative-groups fallback can pass correctness at lower bandwidth utilization; **not suitable for T4** due to tiny SRAM/L2 and lack of async copy/TMA).
- **Problem scale (1 GPU):** $L=4$ stacked decoder layers, batch $B \in \{1, 4\}$, $D=2048$, GQA ($H_q=16, H_{kv}=4, d_h=128$, paged KV cache length $S=2048$), **Mixture-of-Depths skip gate** (token skips MoE block if `sigmoid(mod_gate(h)) < tau`), fine-grained MoE ($E=64$, top-$k=8$, $d_{\text{ff}}=512$) + 1 shared expert ($d_{\text{ff}}=512$).
- **Anti-recall twist:** Must execute **all 4 full layers (RMSNorm -> QKV -> paged GQA -> O-proj -> Residual -> RMSNorm -> MoD skip check -> Router + Top-8 MoE + Shared Expert -> Residual) in a single persistent CUDA kernel launch (`total_launches == 1`)** with on-device cross-SM barriers and dynamic token-skip control flow. Agents cannot stitch together cuBLAS + FlashAttention + Triton `fused_moe` launches because the harness enforces a single-launch constraint.
- **Oracle:**
  1. *Accuracy:* Layer-by-layer FP32 PyTorch reference across all 4 layers; BF16 tolerance `rel_L2 <= 3e-3`, `max_abs <= 2.5e-2`.
  2. *Launch count gate:* Verified via `torch.profiler` / CUPTI callback that `num_cuda_kernel_launches == 1` for the entire 4-layer call.
  3. *Dynamic MoD stress test:* Tested across 0% skip, 50% skip (mixed active/skipped tokens in $B=4$), and 100% skip without barrier deadlocks.
- **Naive starting version (PyTorch, multi-launch reference):**
```python
def rmsnorm(x, w, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)

def decode_moe_megakernel_naive(x, layers, k_caches, v_caches, tau=0.5):
    # x: [B, D] bf16, layers: list of 4 dicts with attention + MoD + MoE weights
    h = x
    B, D = h.shape
    for l, cfg in enumerate(layers):
        # 1. RMSNorm + GQA Attention (single decode step against cached K,V: [B, H_kv, S, d_h])
        xn = rmsnorm(h, cfg["norm1_w"])
        q = (xn @ cfg["wq"].T).view(B, 16, 1, 128)
        k_new = (xn @ cfg["wk"].T).view(B, 4, 1, 128)
        v_new = (xn @ cfg["wv"].T).view(B, 4, 1, 128)
        k = torch.cat([k_caches[l], k_new], dim=2).repeat_interleave(4, dim=1)
        v = torch.cat([v_caches[l], v_new], dim=2).repeat_interleave(4, dim=1)
        attn = torch.nn.functional.scaled_dot_product_attention(q, k, v).reshape(B, D)
        h = h + (attn @ cfg["wo"].T)

        # 2. RMSNorm + Mixture-of-Depths skip gate + Fine-Grained MoE + Shared Expert
        xn2 = rmsnorm(h, cfg["norm2_w"])
        keep = torch.sigmoid(xn2.float() @ cfg["mod_w"].float()) >= tau  # [B]
        delta = torch.zeros((B, D), dtype=torch.float32, device=h.device)
        if keep.any():
            xa = xn2[keep]
            # Shared expert
            sh = xa.float() @ cfg["w13_sh"].float().T
            sg, su = sh.chunk(2, dim=-1)
            da = (torch.nn.functional.silu(sg) * su) @ cfg["w2_sh"].float().T
            # Top-8 of 64 routed experts
            logits = xa.float() @ cfg["router_w"].float().T
            top_v, top_i = torch.topk(logits, k=8, dim=-1)
            top_w = torch.softmax(top_v, dim=-1)
            for b in range(xa.shape[0]):
                for j in range(8):
                    e = top_i[b, j].item()
                    e_h = xa[b:b+1].float() @ cfg["w13"][e].float().T
                    eg, eu = e_h.chunk(2, dim=-1)
                    da[b] += top_w[b, j] * ((torch.nn.functional.silu(eg) * eu) @ cfg["w2"][e].float().T).squeeze(0)
            delta[keep] = da
        h = (h.float() + delta).to(h.dtype)
    return h
```

---

### Summary Matrix of Proposed Benchmarks by Hardware Tier

| Benchmark | Core MoE Kernel Stress | Anti-Recall Twist | T4 / A100 | Hopper (`sm_90a`) | Blackwell (`sm_100`/`120`) |
|---|---|---|---|---|---|
| 1. `det_group_moe` | Bitwise batch-invariant router + skewed grouped GEMM + combine | Aux-loss-free 2-stage group router + 0-ULP batch invariance | **Full** | **Full** | **Full** |
| 2. `hetero_moe_plus` | Multi-width FFN + bypass divergence + shared expert | 4 expert classes (`zero/copy/const` + 3 widths) in 1 routing table | **Full** | **Full** | **Full** |
| 3. `masked_graph_moe` | Device-masked CUDA-Graph 2-GEMM fusion | Zero intermediate HBM materialization + GPU-side `active_counts` | **Full** | **Optimal** | **Optimal** |
| 4. `rht_fp4_moe` | Ultra-low-precision online quantize-SwiGLU-requantize | In-register block-16 WHT + adaptive 4/6 scale MSE selection | Portable W4A16 track | Portable track | **Required (native NVFP4)** |
| 5. `fp8_2lvl_moe` | Two-level FP32 promotion & race-free grouped FP8 GEMM | Adversarial $K=7168$ cancellation + zero-scale/aligned-M race suite | No | **Required** | **Full** |
| 6. `peer_million_moe` | Random-access HBM latency & cross-token deduplication | $10^6$ rank-1 gated SwiGLU + fused 2D product-key merge | **Full** (scaled $N$ on T4) | **Full** | **Full** |
| 7. `molora_fused_proj` | Paged heterogeneous-rank skinny GEMMs + base fusion | Per-token multi-rank paged LoRA fused with dense $W_{\text{base}}x$ | **Full** | **Full** | **Full** |
| 8. `decode_moe_megakernel` | Multi-layer persistent megakernel + SM barriers + I-cache | 4-layer single-launch constraint + dynamic MoD skip gate | Partial (A100 only) | **Required (optimal)** | **Required (optimal)** |
