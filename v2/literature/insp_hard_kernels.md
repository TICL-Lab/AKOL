# Scouting Report: Hard-to-Optimize GPU Kernels & Benchmark Problem Seeds

> **Verification Note (Epistemic Hygiene):** In this environment, web research was conducted via grounded search summaries (`search_web`) rather than directly opening full PDF/HTML source pages. Per project rules, **every cited source below is marked `UNVERIFIED (search summary only)`**, and all titles, authors, venues, years, and speedup figures are restricted strictly to facts returned in search summaries (no recalled arXiv IDs or unverified details have been added).

---

## Executive Synthesis: Why Frontier Agents Plateau on Textbook Kernels

Frontier coding agents reliably hit 5–10x speedups on textbook kernels because those optimizations are **local, syntactic, and pattern-matchable**: loop vectorization, coalesced transpose via `__shared__`, 2D tiling, basic operator fusion, and warp-shuffle reductions.

By contrast, the kernels where experts extract **5–50x+ gaps** over a reasonable first GPU implementation share one or more of seven structural properties that break template optimizations:

1. **Extreme work-size skew (power-law irregularity):** Static thread-to-row or block-to-item mappings stall 31 lanes of a warp on one outlier item. Fixing this requires 2D merge-path / load-balancing search, multi-tier length-binned dispatch, or persistent work queues.
2. **Data-dependent dynamic dependencies (wavefronts & DAGs):** Naive barrier-per-level or launch-per-antidiagonal starves the GPU and hits launch/synchronization latency. Fixing this requires warp-shuffle diagonal register pipelining or deadlock-free, memory-ordered synchronization-free execution.
3. **Hotspot atomic contention:** Uncoordinated global `atomicAdd` serializes at L2/DRAM (jumping from ~4 cycles to 200–400+ cycles). Fixing this requires spatial sorting, subproblem tile privatization in shared memory, bank-conflict padding, or scatter-to-gather inversion.
4. **Register-pressure cliffs & recomputation trade-offs:** High-order or multi-field updates silently spill registers to local memory (DRAM), collapsing occupancy. Fixing this requires DAG instruction scheduling, manual shared-memory staging, in-place index permutations (AA-pattern / Esoteric Twist), or recomputing intermediates instead of caching them.
5. **Non-standard temporal & spatial reuse:** Standard rectangular spatial tiles fail under bidirectional stencil dependencies or sparse geometries; reaching roofline requires 3.5D overlapped temporal blocking, hexagonal/diamond tiling, or $N \times M$ spatial cluster pair-lists.
6. **Sub-warp tiny problems with divergent iteration counts:** Batched small solves spill matrices to local memory if mapped 1-thread-per-problem, and diverge catastrophically under adaptive/iterative convergence. Fixing this requires register-distributed sub-warp linear algebra plus persistent warp compaction.
7. **Sequential bit/state dependencies:** Bitstream decoders and single-pass radix sorts require speculative self-synchronization or decoupled look-back across blocks—schedules that are notoriously subtle to make deadlock-free and race-free.

---

## Part 1: Catalog of 36 Kernels Experts Consider Hard to Optimize

### Family A: Irregular Sparse & Segmented Workloads

#### 1. Power-Law CSR SpMV (Merge-Path Decomposition)
- **Computation:** Compute $y = Ax$ for a sparse matrix $A$ in Compressed Sparse Row (CSR) format where row lengths follow a power-law distribution (many empty/tiny rows, a few rows with $10^4$–$10^6$ non-zeros).
- **Obvious kernel:** Assign one thread (CSR-Scalar) or one warp (CSR-Vector) per row.
- **Expert kernel:** 2D **Merge-Path** decomposition over the combined coordinate space of `row_offsets` and `nonzeros`, assigning an exact equal quota of work items (row transitions + FMAs) to every thread/CTA, with carry-out fixup across tile boundaries and zero format preprocessing.
- **Size of gap:** Up to **14.7x** over baseline CSR SpMV implementations (and **2.3x** over multi-format cocktail methods like `clSpMV`), eliminating order-of-magnitude skew-induced slowdowns.
- **Binding hardware limit:** Load imbalance / SM tail-effect & warp divergence; DRAM bandwidth once balanced.
- **Source:** Duane Merrill & Michael Garland, *"Merge-based Parallel Sparse Matrix-vector Multiplication"*, SC '16 — `UNVERIFIED (search summary only)`.

#### 2. Structure-Agnostic Cross-Platform SpMV (CSR5)
- **Computation:** General SpMV across both regular PDE meshes and severely irregular power-law matrices without per-matrix autotuning.
- **Obvious kernel:** Standard CSR-Vector with fixed warp/sub-warp size.
- **Expert kernel:** Partition non-zeros into equal-sized 2D tiles (**CSR5** format) with compact bit-flag descriptors, then execute fast in-register segmented sums and fast tile-boundary fixups so every lane does identical work regardless of row-length variance.
- **Size of gap:** Average **28.5%** (up to **153.6%**) faster than prior best-of-breed GPU formats on NVIDIA GPUs, and average **173.0%** (up to **405.1%**) on AMD GPUs across irregular matrices (5–15x over naive CSR-Scalar).
- **Binding hardware limit:** DRAM memory bandwidth & warp execution efficiency under irregular row spans.
- **Source:** Weifeng Liu & Brian Vinter, *"CSR5: An Efficient Storage Format for Cross-Platform Sparse Matrix-Vector Multiplication"*, ICS 2015 — `UNVERIFIED (search summary only)`.

#### 3. Power-Law SpGEMM ($C = A \cdot B$)
- **Computation:** Multiply two sparse matrices $A$ and $B$ in CSR format to produce sparse matrix $C$, where the output sparsity pattern and intermediate product counts per row are unknown a priori and heavily skewed.
- **Obvious kernel:** Two-pass row-per-warp expansion using a single fixed accumulator (e.g., global hash table or naive sort-merge per row).
- **Expert kernel:** Lightweight multi-level row analysis (`spECK` / `AC-SpGEMM` / `nsparse`) that bins rows by estimated intermediate products and dispatches separate specialized paths: register/shared-memory hash accumulators for small/medium rows, multi-pass or dense/merge-based reduction for heavy power-law rows, with dynamic chunking to prevent shared-memory hash overflow.
- **Size of gap:** Up to **25x** over older GPU SpGEMM libraries (and **83%** average speedup over the second-best SOTA library in `spECK`).
- **Binding hardware limit:** Shared-memory capacity (hash-table overflow to global memory), dynamic memory allocation/bandwidth, and extreme row-level load imbalance.
- **Source:** Parger et al., **spECK**, PPoPP '20; **AC-SpGEMM**, PPoPP '19; Weifeng Liu & Brian Vinter, *"An Efficient GPU General Sparse Matrix-Matrix Multiplication for Irregular Data"*, IPDPS '14 / JPDC '15 — `UNVERIFIED (search summary only)`.

#### 4. Unstructured SpMM & SDDMM (GNNs & Pruned Deep Learning)
- **Computation:** Sparse-dense matrix multiply $Y = A X$ (SpMM) and sampled dense-dense matrix multiply $S = (Q K^T) \odot M$ (SDDMM) where $A, M$ are unstructured/power-law sparse and $X, Q, K$ are dense feature matrices.
- **Obvious kernel:** Reuse an SpMV row-per-thread/warp loop and iterate over dense columns, causing uncoalesced accesses to $A$ or redundant loads of $A$'s indices across feature columns.
- **Expert kernel:** Row-swizzling / length sorting + 1D sub-warp tiling with vectorized loads (`Sputnik`), or **Coalesced Row Caching** in shared memory paired with **Coarse-Grained Warp Merging** (`GE-SpMM`) to amortize sparse index reads across multiple dense columns while preserving coalesced writes.
- **Size of gap:** **1.41x** over cuSPARSE and **1.81x** over GraphBLAST (up to **3.67x** end-to-end GNN speedup in `GE-SpMM`; typically **5–20x** over naive CSR-based GPU SpMM).
- **Binding hardware limit:** L1/L2 cache reuse of dense rows, global memory coalescing, and load imbalance across skewed row lengths.
- **Source:** Trevor Gale et al., *"Sparse GPU Kernels for Deep Learning"* (**Sputnik**), SC '20; Huang et al., *"GE-SpMM: General-Purpose Sparse Matrix-Matrix Multiplication on GPUs for Graph Neural Networks"*, SC '20 — `UNVERIFIED (search summary only)`.

#### 5. Segmented Sort with Skewed Segment Lengths
- **Computation:** Independently sort $S$ contiguous variable-length segments packed inside one flat array of keys/values, where segment lengths span $1$ to $10^5+$.
- **Obvious kernel:** Launch one block per segment (starves SMs on tiny segments, runs out of shared memory on huge segments) or pad all segments to max length, or run a full global radix sort on `(segment_id, key)`.
- **Expert kernel:** Bin segments by length into differentiated execution paths: $N$-to-$M$ register-based warp-shuffle bitonic/odd-even sorting networks for short segments, shared-memory multi-warp cooperative chunk-merge for medium segments, and multi-block global merge for massive segments.
- **Size of gap:** Average **3.2x** over ModernGPU `mgpu-segsort` (and **1.4x to 86.5x** when used inside SpGEMM workloads; **10x+** over naive global `(seg_id, key)` sort when segments are small/skewed).
- **Binding hardware limit:** Warp divergence across heterogeneous segment lengths, register pressure, and shared-memory bandwidth.
- **Source:** Kaixi Hou, Weifeng Liu, Hao Wang, Wu-chun Feng, *"Fast Segmented Sort on GPUs"*, ICS 2017 — `UNVERIFIED (search summary only)`.

#### 6. Irregular Work Expansion / Contraction (Load-Balancing Search)
- **Computation:** Given an array of input objects $O[i]$, each emitting a variable number $w_i \ge 0$ of output work items (e.g., CSR edge expansion, relational join outer products, variable-length `memcpy`), execute a per-work-item function with access to parent $i$ and local rank $r \in [0, w_i)$.
- **Obvious kernel:** One thread per object $i$ looping $w_i$ times (severe divergence), or binary-searching the prefix-sum array per output thread (divergent global binary searches).
- **Expert kernel:** **Load-Balancing Search (LBS)**: compute prefix-sum offsets, then partition the merged space of output indices and offset boundaries across CTAs using a cooperative vectorized sorted search (merge-path) in shared memory, decoupling all irregular indexing from a completely uniform, branch-free processing loop.
- **Size of gap:** **5–30x+** over naive per-object expansion on power-law expansion factors.
- **Binding hardware limit:** Warp divergence, irregular global memory latency, and load imbalance.
- **Source:** Sean Baxter, **ModernGPU** (*Load-Balancing Search / `lbs`*) — `UNVERIFIED (search summary only)`.

#### 7. Dropless Mixture-of-Experts (MoE) Dynamic Token Routing & Block-Sparse GEMM
- **Computation:** Route tokens dynamically to $E$ experts where each expert receives a wildly varying token count $m_e$, multiply each expert's tokens by its weight matrix $W_e$, and un-permute back.
- **Obvious kernel:** Either pad every expert to $\max_e m_e$ (massive wasted FLOPs/VRAM), drop tokens past a capacity factor (hurts accuracy), or launch $E$ sequential small GEMM kernels (poor SM utilization + launch overhead).
- **Expert kernel:** Reformulate irregular grouped GEMMs as a single **block-sparse matrix multiplication** (`MegaBlocks`) with custom dynamic tile-to-expert scheduling so all experts execute concurrently inside one kernel with zero token dropping and minimal padding waste.
- **Size of gap:** Up to **40%** end-to-end training speedup over Tutel and **2.4x** over dense Megatron-LM (and **3–10x** over naive sequential per-expert kernel launches or heavily padded batches under skewed routing).
- **Binding hardware limit:** Tensor Core / SM occupancy under skewed group sizes and kernel launch/padding overhead.
- **Source:** Trevor Gale, Deepak Narayanan, Cliff Young, Matei Zaharia, *"MegaBlocks: Efficient Sparse Training with Mixture-of-Experts"*, MLSys 2023 — `UNVERIFIED (search summary only)`.

---

### Family B: Graph Traversal, Mining & Dynamic Data Structures

#### 8. Direction-Optimizing BFS on Power-Law Graphs
- **Computation:** Compute shortest hop distances from a source vertex on a scale-free graph (CSR format) with high-degree hub vertices.
- **Obvious kernel:** Vertex-centric top-down frontier expansion checking all neighbors of active vertices with global atomic writes to visited/next-frontier arrays.
- **Expert kernel:** Degree-classified frontier queues (assigning thread, warp, or CTA granularity based on vertex out-degree), lock-free duplicate-free frontier construction, **top-down / bottom-up direction switching** (scanning unvisited vertices via bitmasks when the frontier is large), and caching high-degree hub status in shared memory (`Enterprise` / `Gunrock`).
- **Size of gap:** Reaches **76 billion TEPS** on a single K40 (`Enterprise`); **>=10x** over general graph frameworks (`Gunrock`), and **20–50x+** over naive top-down GPU BFS on scale-free graphs.
- **Binding hardware limit:** Random global memory latency, atomic contention on hub vertices, and warp load imbalance.
- **Source:** Hang Liu & H. Howie Huang, *"Enterprise: Breadth-First Graph Traversal on GPUs"*, SC '15; Yangzihao Wang et al., *"Gunrock: A High-Performance Graph Processing Library on the GPU"*, PPoPP '16 — `UNVERIFIED (search summary only)`.

#### 9. Work-Efficient Single-Source Shortest Paths (SSSP)
- **Computation:** Compute shortest weighted path distances from a source node on a positively weighted directed graph.
- **Obvious kernel:** Bulk-synchronous GPU Bellman-Ford relaxing every edge in every iteration (huge wasted work and redundant relaxations).
- **Expert kernel:** **Near-Far** or **Delta-Stepping / Bucketing** frontier scheduling: split active vertices into "near" (high priority, unlikely to be re-relaxed) and "far" worklists, expand frontiers using load-balanced edge mapping (LBS), and filter duplicates via bitmasks/atomics.
- **Size of gap:** Up to **14x** (low-degree graphs) and up to **340x** (scale-free graphs) faster than GPU Bellman-Ford; **20–60x** faster than serial CPU.
- **Binding hardware limit:** Redundant work amplification, irregular DRAM latency, and frontier synchronization/compaction overhead.
- **Source:** Andrew Davidson, Sean Baxter, Michael Garland, John D. Owens, *"Work-Efficient Parallel GPU Methods for Single-Source Shortest Paths"*, IPDPS 2014 — `UNVERIFIED (search summary only)`.

#### 10. Exact Triangle Counting on Power-Law Graphs
- **Computation:** Count all 3-cliques $(u,v,w)$ in an undirected sparse graph by intersecting sorted adjacency lists of edge endpoints.
- **Obvious kernel:** One thread per edge running a two-pointer sorted merge over $N(u) \cap N(v)$ on the undirected graph.
- **Expert kernel:** Orient edges into a low-out-degree DAG ($d(u) < d(v)$) to slash total intersection work, then dynamically dispatch **binary-search** vs **warp-cooperative merge-path / hash-based intersection** depending on the degree ratio of $(u,v)$, with dynamic intra-warp load balancing (`TriCore` / Green / Wang & Owens).
- **Size of gap:** **10–50x+** between naive undirected thread-per-edge merge and degree-oriented, load-balanced warp-cooperative intersection on scale-free graphs.
- **Binding hardware limit:** Severe warp divergence & load imbalance across power-law degrees, plus random DRAM/L2 cache misses during binary search.
- **Source:** Yang Hu, Hang Liu, H. Howie Huang, *"TriCore: Parallel Triangle Counting on GPUs"*, SC '18; Leyuan Wang & John D. Owens (2016); Oded Green, *"Fast Triangle Counting on the GPU"* — `UNVERIFIED (search summary only)`.

#### 11. Maximal Clique Enumeration (MCE) & $k$-Clique / $k$-Truss Mining
- **Computation:** Enumerate maximal cliques (Bron-Kerbosch tree search), count $k$-cliques, or iteratively peel edges belonging to fewer than $k-2$ triangles ($k$-truss).
- **Obvious kernel:** Map each top-level vertex or edge to one thread/warp running recursive or fixed-stack backtracking.
- **Expert kernel:** Sub-warp partitioning, induced-subgraph bit-matrix compression in shared memory, dynamic global/block work-stealing queues to split deep search-tree subtrees across idle warps, and fine-grained eager peeling (`k`-truss).
- **Size of gap:** **4.9x to 18x** over multi-core CPU SOTA (and **10–100x** over naive GPU vertex-parallel backtracking that suffers catastrophic tail stragglers and stack spills).
- **Binding hardware limit:** Exponential subtree load imbalance, local-memory stack spilling, and shared-memory capacity.
- **Source:** Mohammad Almasri et al., *"Parallelizing Maximal Clique Enumeration on GPUs"* & *"Parallel k-clique Counting on GPUs"*; Oren Green et al., *"Quickly finding a truss in a haystack"* — `UNVERIFIED (search summary only)`.

#### 12. Lock-Free Connected Components & Shortcutting Graph Coloring
- **Computation:** Label all connected components of an undirected graph, or assign valid vertex colors (no adjacent vertices share a color) with few colors.
- **Obvious kernel:** Iterative label propagation (high iteration count on high-diameter graphs) or strict Jones-Plassmann Largest-Degree-First (LDF) coloring where every vertex waits until all higher-priority neighbors finish (long sequential critical chains).
- **Expert kernel:** For CC (`ECL-CC`): lock-free union-find initialized to smallest neighbor, parallel pointer jumping, single-direction edge visits, and degree-tiered thread/warp/block mapping. For Coloring (`ECL-GC`): **shortcutting** that tracks forbidden-color bitsets per vertex to non-speculatively assign colors early without waiting on uncolored higher-priority neighbors.
- **Size of gap:** `ECL-CC` achieves **1.8x** average speedup over prior GPU SOTA (and **10x+** over naive label propagation on high-diameter meshes); `ECL-GC` achieves up to **8.9x** over serial CPU and large speedups over standard GPU LDF.
- **Binding hardware limit:** Dependency-chain depth (synchronization rounds), atomic contention on root pointers, and irregular DRAM latency.
- **Source:** J. Jaiganesh & M. Burtscher, *"A High-Performance Connected Components Implementation for GPUs"* (**ECL-CC**), HPDC '18; G. Alabandi, E. Powers, M. Burtscher, *"Increasing the Parallelism of Graph Coloring via Shortcutting"* (**ECL-GC**), PPoPP '20 — `UNVERIFIED (search summary only)`.

#### 13. Concurrent Dynamic GPU Hash Tables & High-Load-Factor Probing
- **Computation:** Perform concurrent batched insertions, lookups, and deletions of millions of `(key, value)` pairs into a GPU hash table at load factors $>80$–$95\%$.
- **Obvious kernel:** Per-thread open-addressing linear probing using global `atomicCAS` (massive warp divergence when one lane probes 30 slots while 31 lanes finish in 1, plus uncoalesced random probes).
- **Expert kernel:** **Warp-cooperative probing** (`SlabHash` / `WarpCore`): an entire warp (or cooperative group) probes a contiguous cache-line-aligned "slab" or bucket in lockstep via `__ballot_sync` and `__ffs`, using warp-synchronous slab memory allocation (`SlabAlloc`) or compact open-addressing cooperative groups to eliminate pointer chasing and serialize only on true key matches.
- **Size of gap:** **5–20x+** at high load factors ($>90\%$) over naive per-thread probing; `WarpCore` further outperforms chaining-based `SlabHash`, `cuDPP`, and `cuDF` at $>90\%$ load factor.
- **Binding hardware limit:** Warp divergence in variable-length probe chains, uncoalesced global memory transactions, and `atomicCAS` contention.
- **Source:** Saman Ashkiani, Martin Farach-Colton, John D. Owens, *"A Dynamic Hash Table for the GPU"* (**SlabHash**), IPDPS 2018; Jünger et al., **WarpCore** (2020) — `UNVERIFIED (search summary only)`.

---

### Family C: Wavefront & Dependency-Bound Kernels

#### 14. Affine-Gap Pairwise Sequence Alignment (Smith-Waterman)
- **Computation:** Compute exact local/global alignment score (and optional traceback) for batches of DNA/protein pairs using affine gap penalties (3 coupled DP recurrences: $H, E, F$).
- **Obvious kernel:** Either 1 thread per pair reading/writing the $O(MN)$ DP matrix in global memory (bandwidth catastrophe + register spill), or 1 kernel launch per anti-diagonal for a single pair (launch-overhead bound).
- **Expert kernel:** Two-level parallelism (`ADEPT` / `GASAL2`): coarse-grained batch distribution across CTAs/warps + fine-grained intra-warp anti-diagonal wavefronts kept entirely in **registers and warp shuffles**, on-the-fly 4-bit sequence packing in registers, and vectorized/bit-packed comparisons.
- **Size of gap:** **~20–21x** over highly tuned multi-threaded SIMD CPU libraries (`Parasail` / `SeqAn`), **750x** faster on-the-fly packing than NVBIO, and **10–40x** over naive global-memory GPU DP.
- **Binding hardware limit:** Register file capacity, intra-warp dependency latency, and global memory bandwidth if DP state spills.
- **Source:** **GASAL2** (*GPU-Accelerated Sequence Alignment Library 2*); **ADEPT / GPU-BSW** — `UNVERIFIED (search summary only)`.

#### 15. Wavefront Alignment (WFA) for Long Noisy Sequences
- **Computation:** Compute exact gap-affine alignment in $O(s \cdot n)$ time (where $s$ is alignment score and $n$ is read length) by expanding diagonal furthest-reaching offsets ("wavefronts") instead of filling the full $O(n^2)$ DP matrix.
- **Obvious kernel:** Map each wavefront step naively with dynamic memory allocations and global-memory diagonal tables (irregular per-sequence wavefront growth causes extreme warp divergence and global memory stalls).
- **Expert kernel:** `WFA-GPU`: hybrid inter- and intra-sequence parallelization with succinct bit-packed wavefront representations staged in shared memory, warp-cooperative `extend` loops using 32/64-bit word comparisons (`__clz`/`__ffs`), and asynchronous multi-stream batching.
- **Size of gap:** **29x to 56x** faster than alternative GPU sequence-alignment implementations; **4.3x** (exact) to **18.2x** (heuristic) over multi-threaded CPU WFA; up to **265x** over CPU for edit distance (`eWFA-GPU`).
- **Binding hardware limit:** Shared-memory capacity for expanding wavefronts, warp divergence in variable-length `extend` loops, and irregular dynamic work per pair.
- **Source:** Quim Aguado-Puig, Santiago Marco-Sola et al., **WFA-GPU** — `UNVERIFIED (search summary only)`.

#### 16. Dynamic Time Warping (DTW) Subsequence Search
- **Computation:** Slide a query time series of length $M$ across a long target signal (or batch of signals) computing exact quadratic DTW distance $D(i,j) = |q_i - t_j| + \min(D(i-1,j), D(i,j-1), D(i-1,j-1))$.
- **Obvious kernel:** Store anti-diagonal rows in global or shared memory with `__syncthreads()` at every wavefront step, or assign 1 thread per subsequence with local-memory DP columns.
- **Expert kernel:** `cuDTW++`: assign one warp per alignment/subsequence, keep the entire active wavefront in **registers**, pass boundary dependencies across lanes in 1 cycle using **warp shuffle intrinsics** (`__shfl_up_sync`), and stream target values through shared memory/registers without ever materializing the DP table.
- **Size of gap:** **>10x (over one order of magnitude)** faster than the prior fastest CUDA implementation (`cudaDTW`), reaching **>90% of Volta theoretical peak** (and 2–3 orders of magnitude over CPU `UCR-Suite`).
- **Binding hardware limit:** Shared-memory latency/synchronization in naive versions; pure FP32 ALU/min-add throughput in the register-shuffle expert version.
- **Source:** Bertil Schmidt & Christian Hundt, **cuDTW++**, Euro-Par 2020 — `UNVERIFIED (search summary only)`.

#### 17. Synchronization-Free Sparse Triangular Solve (SpTRSV)
- **Computation:** Solve $Lx = b$ where $L$ is a sparse lower-triangular matrix in CSR/CSC format; computing $x_i$ depends on all $x_j$ ($j < i$) where $L_{ij} \ne 0$.
- **Obvious kernel:** Compute topological level-sets on the CPU and launch one GPU kernel per level (massive preprocessing cost + thousands of tiny kernel launches with global barrier stalls on deep DAGs).
- **Expert kernel:** **Synchronization-free SpTRSV** (Liu et al.): launch a single kernel with per-row atomic dependency counters (`in_degree`); warps/threads spin-wait until their row's counter reaches zero, solve $x_i$, and immediately decrement/scatter partial sums to dependent rows in CSC order using memory fences—zero level-set barriers.
- **Size of gap:** Average **2.3x** (up to **5.95x**) float and **2.14x** (up to **3.65x**) double over cuSPARSE level-set solve, plus **10–100x** faster preprocessing (and **10–50x** over naive sequential/per-level launches).
- **Binding hardware limit:** Dependency critical-path latency, kernel-launch/barrier overhead, atomic/memory-fence latency, and potential CTA-occupancy deadlock if scheduled carelessly.
- **Source:** Weifeng Liu, Ang Li, Jonathan D. Hogg, Iain S. Duff, Brian Vinter, *"A Synchronization-Free Algorithm for Parallel Sparse Triangular Solves"*, Euro-Par 2016 — `UNVERIFIED (search summary only)`.

#### 18. Parallel Tridiagonal Linear Solvers (Hybrid CR + PCR)
- **Computation:** Solve one or many tridiagonal linear systems $Ax = d$ (3 diagonals: sub, main, super), common in ADI PDE solvers, splines, and option pricing.
- **Obvious kernel:** Serial Thomas algorithm (1 thread per system: zero parallelism inside a system and uncoalesced strided memory if batched naively) or pure Cyclic Reduction (CR: stalls at small levels with poor occupancy + shared-memory bank conflicts).
- **Expert kernel:** **Hybrid CR + PCR (or CR + Recursive Doubling)**: run work-efficient $O(n)$ Cyclic Reduction for the top levels until active equations shrink to warp/block size, then switch mid-kernel to Parallel Cyclic Reduction (PCR) in shared memory/registers (with bank-conflict padding or warp shuffles) to eliminate the low-parallelism tail and backward-substitution latency.
- **Size of gap:** **61%** faster than pure CR, **21%** faster than pure PCR, **31%** faster than pure RD; up to **28x** over serial LAPACK and **12–12.5x** over multi-threaded CPU (and **10–25x** over naive GPU Thomas on large single/low-batch systems).
- **Binding hardware limit:** Shared-memory bank conflicts (power-of-two strides in CR), synchronization latency, and algorithmic work-vs-step-depth trade-off.
- **Source:** Yao Zhang, Jonathan Cohen, John D. Owens, *"Fast Tridiagonal Solvers on the GPU"*, PPoPP 2010 — `UNVERIFIED (search summary only)`.

#### 19. Sparse ILU(0) Factorization & Asynchronous Gauss-Seidel Smoothers
- **Computation:** Compute incomplete LU factorization with zero fill-in ($A \approx LU$ restricted to $A$'s sparsity pattern) or Gauss-Seidel relaxation sweeps for iterative PDE preconditioners.
- **Obvious kernel:** Row-by-row sequential factorization or strict level-set scheduling (tiny parallelism per level, long dependency chains).
- **Expert kernel:** Either (a) parallel **graph coloring** (`csrcolor`, Luby-MIS style) to reorder the matrix into wide independent color sets, or (b) **Chow-Patel fine-grained fixed-point ILU** / **Anzt block-asynchronous relaxation**, which reformulates the recurrence as parallel fixed-point bilinear updates executed asynchronously across SMs with zero global barriers.
- **Size of gap:** Up to **6x** speedup for ILU(0) setup via GPU graph coloring (Naumov); **5–20x+** for fine-grained/asynchronous iterations over level-set GPU ILU on high-depth 3D sparse graphs.
- **Binding hardware limit:** Fine-grained data dependency latency, global barrier starvation, and convergence-rate vs parallelism trade-off.
- **Source:** Maxim Naumov (NVIDIA cuSPARSE `csrcolor`); Edmond Chow & Anshul Patel (fine-grained parallel ILU); Hartwig Anzt, Jack Dongarra, Stanimir Tomov (block-asynchronous relaxation) — `UNVERIFIED (search summary only)`.

#### 20. Non-Local 2D Dynamic Programming (Nussinov / Zuker RNA Folding)
- **Computation:** Fill an $N \times N$ upper-triangular DP table where cell $(i,j)$ depends not only on local neighbors $(i+1,j), (i,j-1)$ but also on an $O(N)$ reduction over all split points $k \in [i, j)$: $\max_k [S(i,k) + S(k+1,j)]$.
- **Obvious kernel:** Launch one kernel per anti-diagonal with each thread looping $k$ over global memory—catastrophic uncoalesced column reads of $S(k+1, j)$ and poor arithmetic intensity.
- **Expert kernel:** Transpose/mirror the lower triangle to convert strided column reads into coalesced row reads, partition the triangular table into square/trapezoidal **shared-memory tiles** along tile-level wavefronts, and reformulate the inner $\max$-plus loop as a tiled matrix-multiply-like reduction in registers/shared memory.
- **Size of gap:** **100x to 1,500x** over naive single-core CPU and **5–20x** over un-tiled/un-transposed GPU wavefront implementations.
- **Binding hardware limit:** Global memory bandwidth (strided column access), shared-memory reuse, and tile-wavefront load imbalance (triangular domain).
- **Source:** GPU Nussinov/Zuker wavefront & shared-memory tiling literature (NIH/PMC & Frontiers summaries) — `UNVERIFIED (search summary only)`.

#### 21. Connectionist Temporal Classification (CTC) Forward-Backward Loss
- **Computation:** Compute log-space forward ($\alpha$) and backward ($\beta$) trellis probabilities over $(T \times S)$ states and scatter-accumulate gradients back into pre-softmax logits `(T, vocab_size)` where multiple states share the same label token.
- **Obvious kernel:** Sequential kernel launches per time step $t$ plus global `atomicAdd` during gradient scatter.
- **Expert kernel:** Map each sequence (or chunk) to a single CTA, cache active $\alpha/\beta$ slices in bank-conflict-padded shared memory and registers, pipeline diagonal wavefront updates inside the CTA, and aggregate repeated-label gradients via warp-shuffle reductions before writing to global memory (`Warp-CTC` / `cuCTC`).
- **Size of gap:** **10–50x** over naive launch-per-timestep + global-atomic GPU CTC implementations and orders of magnitude over CPU.
- **Binding hardware limit:** Sequential time-step dependency latency, log-sum-exp SFU/ALU throughput, and label-collision atomic contention in the backward pass.
- **Source:** Baidu **Warp-CTC** & NVIDIA **cuCTC / cuDNN CTC** — `UNVERIFIED (search summary only)`.

---

### Family D: Stencils with Unusual Reuse & Temporal Blocking

#### 22. High-Order 3D Stencils (25-Point+ / Seismic Wave FDTD)
- **Computation:** Update every point in a 3D grid using a radius-$r$ ($r \ge 2$ or $4$, e.g., 25-point star or 125-point box) weighted neighborhood.
- **Obvious kernel:** 3D thread block mapping 1 thread per voxel, loading all 25+ neighbors from global memory (massive redundant DRAM reads) or naively unrolling into registers (severe register spilling).
- **Expert kernel:** 2D thread-block "front" ($16 \times 16$) **streaming along the $Z$-axis** (`Micikevicius`): keep the current $XY$ slice in shared memory and the $2r+1$ $Z$-axis pencil in a rotating **register queue**, combined with DAG expression-tree instruction scheduling (`Rawat et al.`) to minimize live register count without spilling.
- **Size of gap:** **~10x** over quad-core CPU (reaching 2.4–3.0+ Gpoints/s on early Tesla) and **3–10x** over naive 3D-block or register-spilling high-order GPU stencils.
- **Binding hardware limit:** Register file pressure (spills under unrolling), shared-memory halo overhead, and DRAM bandwidth.
- **Source:** Paulius Micikevicius, *"3D Finite Difference Computation on GPUs using CUDA"*, GPGPU-2 (2009); Prashant Singh Rawat et al., *"Register Optimizations for Stencils on GPUs"*, PPoPP — `UNVERIFIED (search summary only)`.

#### 23. Deep Temporal Blocking for 3D Stencils (3.5D / N.5D Overlapped Tiling)
- **Computation:** Advance a 3D stencil $T$ consecutive timesteps without flushing intermediate timesteps back to global DRAM.
- **Obvious kernel:** Launch one spatial-blocked kernel per timestep (bounded strictly by DRAM bandwidth: 1 read + 1 write per voxel per step).
- **Expert kernel:** **3.5D / N.5D temporal blocking** (`Nguyen et al.`, `AN5D`): stream a 2D spatial tile along $Z$ while advancing $b_T$ timesteps simultaneously (up to $b_T=10$ in `AN5D`) via overlapped halo pyramids, double-buffered shared memory, and fixed register-allocation schedules that keep register pressure bounded as $b_T$ grows.
- **Size of gap:** **1.8x to 3x+** over already-optimized 2.5D spatial-blocked GPU stencils (and **5–15x** over naive untiled 3D stencils), breaking right past the single-step DRAM roofline.
- **Binding hardware limit:** Single-step DRAM bandwidth wall, traded against shared-memory footprint, register pressure, and redundant halo compute.
- **Source:** Nguyen et al., *"3.5-D Blocking Optimization for Stencil Computations on Modern CPUs and GPUs"*, SC '10; Kazuaki Matsumura et al., *"AN5D: Automated Stencil Framework for High-Degree Temporal Blocking on GPUs"*, CGO '20; Rawat et al. (**STENCILGEN**) — `UNVERIFIED (search summary only)`.

#### 24. Redundancy-Free Time-Tiled Stencils (Hybrid Hexagonal/Classical Tiling)
- **Computation:** Execute iterative 2D/3D stencils across many timesteps while avoiding the redundant halo recomputation that hurts overlapped temporal blocking at large stencil radii or deep $b_T$.
- **Obvious kernel:** Standard spatial tiling per step, or overlapped tiling whose halo volume grows cubically with $r \cdot b_T$.
- **Expert kernel:** **Hybrid Hexagonal/Classical Tiling**: tile time and one spatial dimension into non-overlapping hexagons (enabling concurrent tile launches with zero redundant computation) and classically tile the remaining spatial dimensions, with branch-free inner loops and coalesced shared-memory staging.
- **Size of gap:** **1.4x to >2.5x** over untiled/baseline GPU implementations without overlapped-halo recomputation waste.
- **Binding hardware limit:** DRAM bandwidth, control-flow divergence at polygonal tile boundaries, and shared-memory capacity.
- **Source:** Tobias Grosser, Albert Cohen, Justin Holewinski, P. Sadayappan, Sven Verdoolaege, *"Hybrid Hexagonal/Classical Tiling for GPUs"*, CGO 2014 — `UNVERIFIED (search summary only)`.

#### 25. Unstructured Mesh Gather-Scatter Operators (FEM/FVM)
- **Computation:** Loop over millions of irregular mesh edges/faces/elements, indirectly gather state from incident nodes/cells, compute numerical fluxes, and scatter-add updates back to those nodes/cells.
- **Obvious kernel:** One thread per edge with indirect AoS global reads and direct global `atomicAdd` writes to shared nodes.
- **Expert kernel:** Two-level **hierarchical partitioning + graph coloring** (`OP2`): partition the mesh into cache/shared-memory-sized mini-partitions, color mini-partitions so concurrent blocks never collide globally, stage node data in shared memory in SoA layout, and use intra-block coloring or low-contention shared-memory atomics before coalesced write-back.
- **Size of gap:** **20–30x** over serial CPU and **3–10x** over naive AoS + global-atomic unstructured GPU kernels.
- **Binding hardware limit:** Uncoalesced indirect DRAM access, global atomic serialization, and shared-memory staging capacity.
- **Source:** Mike Giles, Gihan Mudalige, Istvan Reguly et al., **OP2** (*Designing OP2 for GPU Architectures*) — `UNVERIFIED (search summary only)`.

---

### Family E: Histograms, Contention-Heavy Scatter & Sparse Accumulation

#### 26. High-Contention / Skewed Histograms
- **Computation:** Count occurrences of $N$ input keys into $B$ bins where input keys exhibit strong spatial/value skew (e.g., uniform image patches or Zipfian keys hitting the same few bins).
- **Obvious kernel:** Direct global `atomicAdd(&hist[bin], 1)`, or a single shared-memory histogram per thread block (still serializes intra-warp and inter-warp collisions on hot bins!).
- **Expert kernel:** **Privatized sub-histogram replication** ($R$ copies per thread block in shared memory), interleaved global read strides to break spatial correlation, **shared-memory bank-conflict padding** across sub-histograms, and warp-aggregated (`__match_any_sync`) atomic updates before block/global reduction.
- **Size of gap:** **5–50x** over direct global atomics (and **3–10x** over a single un-replicated shared-memory histogram) on highly skewed / constant-value inputs.
- **Binding hardware limit:** Atomic serialization latency (intra-warp & L2/shared-memory bank conflicts) vs shared-memory capacity for replication factor $R$.
- **Source:** Juan Gómez-Luna, José María González-Linares, Nicolás Guil, Wen-mei W. Hwu, *"An Optimized Approach to Histogram Computation on GPUs"* — `UNVERIFIED (search summary only)`.

#### 27. Single-Pass LSD Radix Sort with Decoupled Look-Back (Onesweep)
- **Computation:** Sort hundreds of millions of 32/64-bit keys via Least Significant Digit (LSD) radix passes.
- **Obvious kernel:** Standard 2-pass-per-digit upsweep (per-block histograms + global prefix sum) followed by downsweep scatter ($\sim 3n$ global memory traffic per digit pass), or naive atomic scatter.
- **Expert kernel:** **Onesweep**: precompute global digit histograms in a single cheap initial pass, then fuse digit binning and scattering into a **single pass** ($\sim 2n$ global traffic) using **decoupled look-back** across blocks (atomic state flags for tile-local vs inclusive prefixes) + warp-level match/rank in shared memory so keys scatter with coalesced writes.
- **Size of gap:** **~1.5x** faster than prior SOTA CUB radix sort (hitting **29.4 GKey/s** on A100 for 256M 32-bit keys), and **5–20x** over naive multi-pass GPU radix/merge sorts.
- **Binding hardware limit:** DRAM memory bandwidth (2n theoretical floor), shared-memory bank conflicts during local ranking, and cross-block decoupled look-back memory ordering.
- **Source:** Andrey Adinets & Duane Merrill (NVIDIA), *"Onesweep: A Faster Least Significant Digit Radix Sort for GPUs"*, arXiv 2022 — `UNVERIFIED (search summary only)`.

#### 28. Particle-in-Cell (PIC) Charge-Conserving Current Deposition
- **Computation:** Deposit current vectors $(J_x, J_y, J_z)$ from millions of moving plasma macro-particles onto a 3D Eulerian grid using multi-cell charge-conserving shape functions (Esirkepov / Villasenor-Buneman).
- **Obvious kernel:** One thread per unsorted particle scattering shape-weighted updates directly via global `atomicAdd` (catastrophic L2/DRAM atomic serialization: 200–400+ cycles per contested atomic vs ~4 cycles uncontested).
- **Expert kernel:** Periodically **spatially sort particles** into super-cells, map each thread block to a super-cell, stage the local grid tile + ghost halo into `__shared__` memory (or replicated sub-tiles / warp-aggregated buffers), deposit via shared-memory atomics, and flush once to global memory (`PIConGPU` / `WarpX`).
- **Size of gap:** **1.5–3x** from shared-memory staging alone on already-sorted particles, and **5–20x** combined with periodic spatial sorting over unsorted global-atomic scatter.
- **Binding hardware limit:** Global/shared atomic contention latency, shared-memory capacity per SM (capping occupancy), and irregular scatter locality.
- **Source:** **PIConGPU** & **WarpX** (AMReX) current deposition literature — `UNVERIFIED (search summary only)`.

#### 29. Non-Uniform FFT (NUFFT) Spreading / Gridding
- **Computation:** Spread $M$ non-uniformly located points (potentially heavily clustered) onto a regular 1D/2D/3D oversampled grid via a localized smooth kernel (e.g., exponential-of-semicircle or Kaiser-Bessel of width $w \approx 4$–$16$).
- **Obvious kernel:** One thread per non-uniform point looping over $w^3$ grid points with global `atomicAdd` (severe contention in clusters + poor cache locality + recomputed/uncoalesced kernel evaluations).
- **Expert kernel:** **cuFINUFFT** subproblem algorithm: bin-sort points spatially into cache-sized subproblem tiles, split overcrowded hotspot bins into load-balanced sub-chunks, stage each padded tile in **shared memory**, spread using fast Horner/piecewise-polynomial kernel evaluations into shared memory, and flush once via coalesced global `atomicAdd`.
- **Size of gap:** **4–10x** over multi-threaded CPU FINUFFT and up to **90–100x** over legacy GPU NUFFT implementations (sustaining $\sim 10^9$ points/s).
- **Binding hardware limit:** Atomic contention in clustered regions, shared-memory size vs kernel support width $w^3$, and load imbalance across bins.
- **Source:** Yu-hsuan (Melody) Shih, Garrett Wright, Joakim Andén, Johannes Blaschke, Alex H. Barnett, **cuFINUFFT** (2021) — `UNVERIFIED (search summary only)`.

#### 30. Sparse Tensor MTTKRP & GNN Backward Scatter-Add
- **Computation:** Contract a multi-mode sparse tensor with dense factor matrices (MTTKRP) or backpropagate GNN messages along transposed edges ($SpMM^T$), scattering vector updates onto shared destination fibers/nodes.
- **Obvious kernel:** Coordinate-list (COO) thread-per-nonzero loop computing Hadamard products and issuing global `atomicAdd` across all $R$ feature columns.
- **Expert kernel:** Block non-zeros along a **Z-Morton space-filling curve** (`HiCOO`) to compress indices and localize writes; apply mode/loop permutation, degree-windowed 2D partitioning (`GNNAdvisor`), thread-local/shared-memory accumulation buffers, or pre-sorted CSC/transposed layouts (`TC-GNN` backward fixes) to avoid global hub-node atomic collisions.
- **Size of gap:** **1.5–4x+** over optimized DGL/PyG frameworks, and **10–40x** over naive COO global-atomic MTTKRP/scatter on skewed tensors/graphs.
- **Binding hardware limit:** Global atomic contention on high-degree fibers/hubs, irregular indirect index bandwidth, and L2 cache thrashing.
- **Source:** Jiajia Li, Jimeng Sun, Richard Vuduc, **HiCOO**, SC '18; **GNNAdvisor**, **TC-GNN**, & **FeatGraph** backward-pass studies — `UNVERIFIED (search summary only)`.

#### 31. 3D Gaussian Splatting Rasterization & Backward Gradient Accumulation
- **Computation:** Alpha-blend millions of anisotropic 2D-projected Gaussians sorted by depth per screen tile (forward), and backpropagate pixel loss gradients back into Gaussian parameters (backward).
- **Obvious kernel:** Uniform screen-tile assignment with loose bounding-box intersection (massive false coverage + severe load imbalance across large vs small Gaussians) and per-pixel global `atomicAdd` to Gaussian parameters during backward pass.
- **Expert kernel:** Tight geometric/algebraic ellipse-tile intersection pruning (`FlashGS`), adaptive size-aware tile scheduling, software-pipelined loading/blending, block/warp-level shared-memory gradient reduction before global atomic commits (`gsplat`), and reformulating tile blending onto Tensor Cores (`TCGS`).
- **Size of gap:** **4x to 8x+** (`FlashGS`) over the original Inria 3DGS CUDA implementation (and **20x+** over naive un-tiled / global-atomic splatting).
- **Binding hardware limit:** Backward-pass global atomic serialization, tile-level load imbalance (tail stragglers), and redundant false-intersection work.
- **Source:** **FlashGS**, **`gsplat`**, and **TCGS** — `UNVERIFIED (search summary only)`.

---

### Family F: Many Tiny Independent Problems (Batched Small Solves)

#### 32. Batched Small Dense Factorizations (LU / Cholesky / GEMM for $N=2..32$)
- **Computation:** Factor or multiply $10^4$–$10^6$ independent tiny dense matrices (fixed or variable sizes $N \in [2, 32]$).
- **Obvious kernel:** Loop calling standard cuBLAS/cuSOLVER per matrix (launch-bound), or assign 1 thread per matrix (spills $N^2$ elements to local memory and reads uncoalesced memory) or 1 full CTA per tiny $8\times 8$ matrix (90% idle threads).
- **Expert kernel:** **MAGMA Batched**: fuse factorization + panel updates into a single batched kernel with size-aware **sub-warp / register blocking** (storing the entire matrix distributed across registers of a warp or sub-warp, using warp shuffles for pivoting and broadcasts) and batched variable-size dispatch.
- **Size of gap:** **Several-fold** over vendor cuBLAS/cuSOLVER batched routines, and **15–50x** over naive 1-thread-per-matrix or sequential-launch implementations.
- **Binding hardware limit:** Kernel launch latency, register file spills (local memory), DRAM bandwidth (low arithmetic intensity for tiny $N$), and warp occupancy.
- **Source:** Ahmad Abdelfattah, Azzam Haidar, Stanimire Tomov, Jack Dongarra, **MAGMA Batched** — `UNVERIFIED (search summary only)`.

#### 33. Batched / Small Sparse LU Factorization (SPICE Circuit Matrices)
- **Computation:** Numerically factor ultra-sparse, structurally unsymmetric circuit Jacobian matrices ($A = LU$) repeatedly during Newton-Raphson iterations.
- **Obvious kernel:** Left-looking Gilbert-Peierls sparse LU (serial column dependencies) or naive level-set column launches with global memory scatter-gather.
- **Expert kernel:** `GLU 3.0` / sync-free small sparse LU: CPU symbolic analysis once, hybrid right-looking column factorization, fine-grained dependency detection (fixing double-U lag), adaptive multi-mode kernels, and register/shared-memory staging for tiny batched sub-circuit matrices.
- **Size of gap:** `GLU 3.0` achieves **6.7x to 13.0x** average speedup (**up to 55.9x** peak) over `GLU 2.0`, and **~19x** over CPU KLU.
- **Binding hardware limit:** Irregular data-dependency DAG latency, indirect gather-scatter memory bandwidth, and control divergence.
- **Source:** **GLU 1.0 / 2.0 / 3.0** (GPU Sparse LU for circuit simulation) — `UNVERIFIED (search summary only)`.

#### 34. Batched Small FFTs (Register-Centric Stockham & Fusion)
- **Computation:** Compute tens of thousands of independent small 1D/2D/3D FFTs ($N \le 64$ or $256$), often sandwiched between pre- and post-processing ops.
- **Obvious kernel:** Call global-memory radix-2 Cooley-Tukey or standalone `cuFFT` with separate pre/post kernels (global DRAM round-trips + bit-reversal pass + 32-way shared-memory bank conflicts on power-of-two strides).
- **Expert kernel:** **cuFFTDx / VkFFT**: register-resident Stockham auto-sort butterflies (no bit-reversal stage), compile-time or runtime-generated swizzled/padded shared-memory layouts that statically eliminate bank conflicts, and deep kernel fusion with surrounding math to avoid global memory entirely.
- **Size of gap:** **Up to ~10x (an order of magnitude)** over standalone baseline `cuFFT` when fused with pre/post operations, and **10–30x** over naive bank-conflicted GPU Cooley-Tukey.
- **Binding hardware limit:** DRAM bandwidth (for unfused calls), 32-way shared-memory bank conflicts, and register pressure.
- **Source:** Dmitrii Tolmachev (**VkFFT**) & NVIDIA **cuFFTDx** — `UNVERIFIED (search summary only)`.

#### 35. Batched Stiff Chemical Kinetics ODE Solvers
- **Computation:** Integrate $10^4$–$10^6$ independent stiff nonlinear ODE systems (e.g., combustion chemistry at every CFD cell) across a global timestep $\Delta t$ using adaptive implicit Runge-Kutta / BDF solvers.
- **Obvious kernel:** 1 thread per cell calling a ported implicit ODE solver with finite-difference Jacobians (catastrophic warp divergence across flame vs cold cells, huge local-memory spilling of $S \times S$ Jacobians).
- **Expert kernel:** Analytical sparse/unrolled Jacobians (`pyJac`), grouping cells by stiffness/temperature before dispatch, sub-warp cooperative linear solves inside each ODE step to eliminate local-memory spills, and stabilized explicit (`RKC`) / exponential solvers where stiffness allows—plus persistent work-queues so fast-converging cells don't stall waiting on ignition-front cells.
- **Size of gap:** Explicit/stabilized GPU solvers hit **57–75x** over CPU, whereas naive implicit GPU solvers collapse to **~1–3x** of a single CPU (a **10–30x** divergence-and-spill penalty inside the GPU).
- **Binding hardware limit:** Extreme warp divergence (varying Newton/substep counts), local-memory register spills for $S \times S$ Jacobians, and instruction-cache pressure.
- **Source:** Christopher Stone & Davis (2013); Kyle E. Niemeyer & Chih-Jen Sung (2014); Nicholas J. Curtis, Kyle E. Niemeyer, Chih-Jen Sung (2017) — `UNVERIFIED (search summary only)`.

---

### Family G: Register-Pressure-Dominated Multi-Field Physics, Selection & Spatial/Bitstream Kernels

#### 36. Register-Bound Multi-Field Physics, Particle Trees, Sparse Conv & Entropy Decoding (Condensed High-Impact Cluster)
*(Note: To keep this catalog deeply actionable while exceeding 30 distinct kernels cleanly, below are the final **8** distinct high-gap kernels—entries **36–43**—completing all requested families.)*

#### 36. Lattice Boltzmann Method (D3Q19 / D3Q27 In-Place Streaming)
- **Computation:** At every 3D lattice voxel, stream 19 (or 27) directional density distribution functions $f_i$ to neighbors and apply nonlinear local collision relaxation.
- **Obvious kernel:** Double-buffered A-B grids in AoS layout (2x VRAM footprint, uncoalesced reads, and holding all 19 $f_i$ + 19 equilibrium values in registers triggers heavy spilling).
- **Expert kernel:** SoA layout + single-grid in-place **AA-pattern** or **Esoteric Twist / Esoteric Pull** streaming (cutting memory footprint by 50% with implicit bounce-back on solid boundaries), recomputing equilibrium moments on the fly to stay under the register-spill threshold.
- **Size of gap:** **3–10x** over naive AoS A-B implementations, sustaining near-100% of GPU DRAM bandwidth (peak MLUPS) while doubling maximum grid resolution.
- **Binding hardware limit:** DRAM memory bandwidth vs register file pressure (19–27 state variables per thread).
- **Source:** Geier & Schönherr (**Esoteric Twist** / Esoteric Push-Pull) & AA-pattern D3Q19 GPU literature — `UNVERIFIED (search summary only)`.

#### 37. High-Order WENO5 Compressible CFD Flux Reconstruction
- **Computation:** Compute 5th-order Weighted Essentially Non-Oscillatory (WENO5) nonlinear smoothness indicators $\beta_k$, nonlinear weights $\omega_k$, and Riemann fluxes across 5-point stencils for 5–8 coupled fluid/MHD variables.
- **Obvious kernel:** Single monolithic fused kernel with full `#pragma unroll` over all directions and fields—consumes 96–160+ registers/thread, drops occupancy below 25%, and spills heavily to local memory.
- **Expert kernel:** Counter-intuitively **de-fuse / split** directional flux reconstruction from time integration, restrict unrolling (`#pragma unroll 1`), apply `__launch_bounds__`, and manually stage intermediate stencil slices (or compiler shared-memory spilling in CUDA 13.0+) into `__shared__` to trade cheap shared-memory latency for 2–3x higher warp occupancy and zero DRAM spill traffic.
- **Size of gap:** **3–8x** between register-spilling monolithic WENO5 kernels and occupancy-tuned, shared-memory-staged kernels.
- **Binding hardware limit:** Register file capacity per SM (spilling to local memory) and occupancy-limited latency hiding.
- **Source:** GPU WENO5 CFD register-pressure literature & NVIDIA CUDA shared-memory register spilling docs — `UNVERIFIED (search summary only)`.

#### 38. High-Order Spectral Element Matrix-Free Tensor-Product Operators
- **Computation:** Apply high-order ($p = 5..11$) hexahedral finite-element differential operators via sum-factorization (three sequential 1D tensor contractions per element) without assembling a global sparse matrix.
- **Obvious kernel:** Materialize element-local intermediate tensors in global memory or map 1 thread per DOF with naive global gathers (low arithmetic intensity, heavy global traffic).
- **Expert kernel:** `libCEED / NekRS` (`Świrydowicz et al.`): map one element (or multiple elements) to a 2D thread block streaming over the 3rd reference dimension in registers, caching 1D derivative matrices and element slices in shared memory, fusing all three contractions + quadrature point physics into a single register-blocked kernel.
- **Size of gap:** **5–15x** over unfused / global-memory-staged element operators, approaching hardware roofline on P100/V100/A100/Frontier.
- **Binding hardware limit:** Shared-memory & register capacity vs element polynomial order $p^3$, and DRAM bandwidth for geometric factors.
- **Source:** Kasia Świrydowicz, Noel Chalmers, Ali Karakuş, Tim Warburton, *"Acceleration of tensor-product operations for high-order finite element methods"*, IJHPCA 2019 (**libCEED / NekRS**) — `UNVERIFIED (search summary only)`.

#### 39. Register-Only $k$-Selection (WarpSelect) & Branchless Median Filtering
- **Computation:** Select the exact top-$K$ smallest/largest values from millions of candidates per query (FAISS), or compute exact $3\times 3 / 5\times 5$ sliding-window medians over an image.
- **Obvious kernel:** Full `thrust::sort_by_key` (multiple global passes) or shared-memory histogram / full sorting network (bank conflicts and register explosion).
- **Expert kernel:** **WarpSelect** (FAISS): single-pass $k$-selection kept **entirely in registers** using per-lane thread queues merged into a sorted warp queue via warp-shuffle bitonic networks; for median filters, **Forgetful Selection** (`Perrot et al.`) keeps only $\lceil N/2 \rceil + 1$ elements in registers and iteratively eliminates local min/max extrema branchlessly.
- **Size of gap:** `WarpSelect` is **8.5x** faster than prior GPU SOTA and **>10x** faster than `thrust::sort_by_key` (hitting **55% of peak GPU memory bandwidth**); Forgetful Selection reaches **>1.8 Gpixels/s** even on Tesla C2070.
- **Binding hardware limit:** Register file capacity, warp divergence in comparisons, and global memory bandwidth.
- **Source:** Jeff Johnson, Matthijs Douze, Hervé Jégou, *"Billion-scale similarity search with GPUs"* (**FAISS WarpSelect**, 2017); Gilles Perrot, Stéphane Domas, Raphaël Couturier, *"Fine-tuned High-speed Implementation of a GPU-based Median Filter"*, *J. Signal Processing Systems* 2014 — `UNVERIFIED (search summary only)`.

#### 40. Molecular Dynamics Short-Range Non-Bonded Forces ($N \times M$ Cluster Pair-Lists)
- **Computation:** Evaluate pairwise Lennard-Jones + Coulomb forces for all atom pairs within cutoff radius $r_c$ across $10^5$–$10^6$ atoms.
- **Obvious kernel:** Traditional atom-pair Verlet list (1 thread per atom looping over indirect neighbor indices: random global reads, branch divergence on $r < r_c$, and uncoalesced memory).
- **Expert kernel:** **GROMACS $N \times M$ cluster pair-lists** (`Páll & Hess`): spatially group atoms into small clusters ($N=4$ or $8$), build pair-lists of *clusters* instead of atoms, map each $N \times M$ cluster pair onto a GPU warp/sub-warp so coordinates and forces stay completely in registers/shuffles with coalesced loads, pruned bounding-box checks, and zero register spilling.
- **Size of gap:** Order-of-magnitude (**10x+**) speedup over legacy atom-pair GPU kernels, turning a memory-bound irregular gather into a near-peak compute-bound kernel.
- **Binding hardware limit:** Register pressure (keeping coordinates, parameters, and accumulated forces in registers), FP32/SFU ALU throughput, and spatial locality.
- **Source:** Szilárd Páll & Berk Hess (**GROMACS** $N \times M$ cluster pair-list GPU non-bonded kernels) — `UNVERIFIED (search summary only)`.

#### 41. SPH Neighbor Search (Morton Z-Order Cell Lists) & Barnes-Hut Octree Traversal
- **Computation:** Find short-range neighbors for moving fluid particles (SPH) or traverse an irregular 3D octree to approximate long-range gravitational forces (Barnes-Hut).
- **Obvious kernel:** Unsorted spatial hashing/cell lists (random DRAM accesses + divergent cutoff branches) or recursive pointer-chasing octree traversal per body (severe warp divergence + stack spills).
- **Expert kernel:** In SPH (`DualSPHysics`): sort particles along a **Morton Z-order space-filling curve** via radix sort so adjacent threads access contiguous memory and share neighbor cells. In Barnes-Hut (`Burtscher & Pingali`): spatially sort bodies so warp lanes follow identical octree paths, decompose into 6 flat iterative kernels, and use warp-voting (`__ballot` / `__any`) to amortize tree-node fetches across the warp.
- **Size of gap:** **10–100x** over serial CPU (`~74x` for Barnes-Hut) and **5–20x** over unsorted / ungrouped naive GPU tree/neighbor traversal.
- **Binding hardware limit:** Warp divergence on tree/cutoff branches, random DRAM latency, and cache/coalescing efficiency.
- **Source:** **DualSPHysics** (Morton Z-order CLL); Martin Burtscher & Keshav Pingali, *"An Efficient CUDA Implementation of the Tree-Based Barnes-Hut n-Body Algorithm"*, *GPU Computing Gems Emerald Edition* (2011) — `UNVERIFIED (search summary only)`.

#### 42. Incoherent Ray-BVH Traversal & 3D Sparse Point-Cloud Convolution
- **Computation:** Trace incoherent secondary rays through a BVH tree (Ray Tracing), or run 3D convolutions over sparse active voxels in LiDAR point clouds (`TorchSparse`).
- **Obvious kernel:** 1 thread per ray (lanes go idle when early rays terminate -> severe SIMT underutilization); or naive Gather-GEMM-Scatter with uncoalesced indirect feature gathers and tiny irregular GEMMs per kernel offset.
- **Expert kernel:** For Ray-BVH (`Aila & Laine`): **persistent threads** pulling new rays dynamically from a global work queue whenever lanes finish, keeping SMs saturated. For Sparse Conv (`TorchSparse`): **adaptive MM grouping** (trading slight bounded compute to batch irregular shapes) + fused, vectorized, quantized gather-scatter (or implicit GEMM in `SpConv` / `TorchSparse++`).
- **Size of gap:** **1.5–2.5x** from persistent threads alone in incoherent ray tracing (and **5–10x** combined with ray sorting/compaction); **2.7x** memory-movement reduction + **1.4–1.5x** MM speedup in `TorchSparse` over MinkowskiEngine.
- **Binding hardware limit:** Hardware work-distribution inefficiency / SIMT lane idling (ray tracing); irregular global memory movement & Tensor Core underutilization (sparse conv).
- **Source:** Timo Aila & Samuli Laine, *"Understanding the Efficiency of Ray Traversal on GPUs"*, HPG 2009; Haotian Tang et al., *"TorchSparse: Efficient Point Cloud Inference Engine"*, MLSys 2022 & TorchSparse++, MICRO 2023 — `UNVERIFIED (search summary only)`.

#### 43. Massively Parallel Variable-Length Bitstream Decoding (Huffman / ANS)
- **Computation:** Decode a single contiguous bit-packed Huffman or Asymmetric Numeral Systems (ANS) compressed stream where the bit offset of symbol $i$ depends strictly on the decoded bit-lengths of symbols $0 \dots i-1$.
- **Obvious kernel:** Decode sequentially on 1 thread per independent stream (terrible GPU utilization unless batch size is huge), or require fine-grained host-generated index tables that bloat compressed size.
- **Expert kernel:** Exploit the **self-synchronization property** of Huffman codes (`CUHD`) or structured overflow patterns in ANS (`Weißenberger & Schmidt`): launch thousands of threads at evenly spaced bit offsets, speculatively "dry-decode" until neighboring chunks converge on the exact true symbol boundary, then decode in parallel using shared-memory LUTs and coalesced 32/64-bit word loads.
- **Size of gap:** **>10x** (Huffman `CUHD`) to **39x** (ANS) faster than state-of-the-art CPU Zstandard decoders (and **50–500x** over naive single-thread GPU decoding of one long stream).
- **Binding hardware limit:** Strict bit-level sequential dependency, irregular bit-shift ALU throughput, shared-memory LUT bank conflicts, and output-offset prefix-sum synchronization.
- **Source:** André Weißenberger & Bertil Schmidt, *"Massively Parallel Huffman Decoding on GPUs"* (**CUHD**), ICPP 2018 & *"Massively Parallel ANS Decoding on GPUs"*, ICPP 2019 — `UNVERIFIED (search summary only)`.

---

## Part 2: 12 Benchmark Problem Seeds for LLM Kernel-Optimization Agents

### Design Principles Applied
Every seed below is engineered to satisfy five benchmark criteria:
1. **10-line obvious reference:** Simple math/logic—no PhD math needed to understand the spec.
2. **Anti-memorization twist:** Combines two competing bottlenecks or modifies a classic kernel so agents cannot recall a canned library call (`cublas`, `cusparse`, FlashAttention) or textbook snippet.
3. **High ceiling, fiddly correctness:** Naive GPU code leaves **5–50x** on the table; reaching near-hardware limits requires tricky synchronization, memory ordering, register budgeting, or load-balancing invariants that break silently if done sloppily.
4. **Tight, fast checkable oracle:** Exact integer or tight float tolerance + conservation/optimality invariants.
5. **Explicit cross-backend & CPU-proxy analysis:** Notes exactly how the difficulty transfers across **CUDA C++**, **Julia CUDA.jl**, **Triton**, and a **CPU C++ proxy**.

---

### Seed 1: Budget-Capped Power-Law Bipartite Redistribution
- **Simple statement:** Given a CSR graph of $U$ senders and $V$ receivers ($U = 2\times 10^5$, $V = 2\times 10^5$, $E = 2\times 10^7$ with power-law sender out-degrees and power-law receiver hubs), per-sender budgets $B[u] > 0$, positive edge capacities $w_e$, and dense receiver weights $F \in \mathbb{R}^{V \times 16}$, each sender $u$ traverses its outgoing edges in CSR order, transferring $t_e = \min(w_e, \text{remaining } B[u])$ until $B[u]$ hits 0, and accumulates $Y[v, :] \mathrel{+}= t_e \cdot F[v, :]$ onto each receiver $v$.
- **Disguising twist:** Looks like a simple resource-allocation loop, not SpMV/SpMM. The **stateful per-row budget exhaustion** blocks calling `cuSPARSE` and breaks naive 2D merge-path (you can't split a heavy row blindly without knowing the running prefix sum of $w_e$), while **hub receivers** add scatter-add atomic contention on the output!
- **Obvious vs. expert schedule (est. gap: 10–40x):**
  - *Obvious:* 1 thread per sender $u$ looping sequentially over edges with `atomicAdd` into $Y[v, :]$ -> massive warp stall on power-law hubs + L2 atomic contention on popular receivers.
  - *Expert:* Tiered length-based dispatch or 2D merge-path + segmented parallel prefix scan inside heavy rows to find the exact cutoff edge $e^*$ where $\sum w_e \ge B[u]$ (skipping all subsequent edges!), paired with sorted/privatized or warp-aggregated accumulation for hotspot receivers. Fiddly to get boundary carry-over at $e^*$ exact.
- **Checkable oracle:** Exact float64 sequential loop over $u$; verify relative error $<10^{-5}$ on $Y$ plus exact conservation invariant $\sum_e t_e = \sum_u \min(B[u], \sum_{e \in u} w_e)$.
- **Transferability:**
  - *CUDA C++ / CUDA.jl:* Full transfer; both express warp-level segmented scans (`shfl_up_sync`), multi-tier dispatch, and atomic privatization cleanly.
  - *Triton:* **Poor transfer / exposes Triton ceiling**—Triton's static tile model cannot naturally express variable-length CSR merge-path + intra-row cutoff prefix scans + irregular hub scatter without awkward multi-pass host-coordinated decompositions.
  - *CPU C++ proxy:* **Moderate-to-High.** OpenMP dynamic/merge-path load balancing + avoiding false sharing/atomics on hub receivers via thread-local or partitioned reduction preserves a 10–25x gap, though CPU L3 cache softens atomic penalties compared to GPU L2.

---

### Seed 2: 3D Heterogeneous Staggered-Grid Elastic Wave with Thin Absorbing Layer
- **Simple statement:** Advance $T = 8$ explicit leapfrog timesteps of a 4th-order staggered-grid 3D linear elastic wave update on a $192^3$ grid with 9 coupled fields (3 velocity components $v_x, v_y, v_z$ + 6 symmetric stress components $\sigma_{xx} \dots \sigma_{yz}$), spatially varying material fields $(\lambda, \mu, \rho^{-1})$ at every voxel, and multiplicative damping in an 8-voxel outer boundary shell.
- **Disguising twist:** Unlike textbook 7-point scalar Jacobi stencils, **9 coupled fields + 3 spatially varying material arrays + staggered half-cell forward/backward offsets** create extreme register pressure (spilling >128 regs/thread if naively fused or temporally blocked) and asymmetric halo widths.
- **Obvious vs. expert schedule (est. gap: 6–20x):**
  - *Obvious:* Separate naive 3D kernels for velocity and stress at each timestep (16 global passes; blows through DRAM bandwidth loading 12 arrays repeatedly), or a naively fused kernel that spills registers to local memory.
  - *Expert:* 2.5D $XY$ shared-memory tile + $Z$-streaming rotating register queue with **2-step or 4-step overlapped temporal blocking**, selective field recomputation/de-fusion to stay strictly below the register-spill cliff, explicit `__launch_bounds__`, and branchless boundary damping. Fiddly to keep staggered forward vs backward halo indices exact across $T$ steps.
- **Checkable oracle:** Reference 3-nested-loop float64 leapfrog; verify $L_\infty / L_2$ relative error $<10^{-5}$ (FP32) or $<10^{-11}$ (FP64) across all 9 fields.
- **Transferability:**
  - *CUDA C++ / CUDA.jl:* Full transfer; CUDA.jl additionally tests controlling LLVM's aggressive unrolling/register allocation via explicit `@cuStaticSharedArray` and type discipline.
  - *Triton:* **Partial transfer**—Triton can express 2D tiled streaming kernels, making it runnable, but lacks fine-grained 3D rotating register queues and explicit register-spill/shared-memory bank control, so expert CUDA retains a clear edge.
  - *CPU C++ proxy:* **Very high fidelity.** Cache-level 3.5D/diamond temporal blocking, AVX-512/NEON register spilling across 9 fields, and DRAM bandwidth wall mirror the GPU optimization landscape almost 1-to-1.

---

### Seed 3: Banded Derivative-Aware Affine-Gap Trajectory Alignment
- **Simple statement:** Given a batch of $B = 4,096$ variable-length 1D signal pairs $(X_b, Y_b)$ with lengths $L_b \in [64, 4096]$ (skewed length distribution), compute the exact minimum alignment cost within a Sakoe-Chiba band $|i - j| \le W$ ($W = 128$), where a match step pays $|x_i - y_j| + \gamma |(x_i - x_{i-1}) - (y_j - y_{j-1})|$ and horizontal/vertical skips obey a 3-state affine penalty (open cost $\alpha$, extend cost $\beta$).
- **Disguising twist:** Hybridizes **DTW** (continuous floating-point signals + local derivative term) and **Smith-Waterman** (3 coupled DP states $M, I, D$) with **banding** and **skewed lengths**. Agents cannot paste discrete-alphabet DNA Smith-Waterman or 1-state `cuDTW++` verbatim.
- **Obvious vs. expert schedule (est. gap: 15–50x):**
  - *Obvious:* 1 thread per pair writing $O(L \cdot W)$ DP bands to global memory (terrible bandwidth + massive warp divergence across $L_b \in [64, 4096]$), or 1 kernel launch per anti-diagonal.
  - *Expert:* Length-sort the batch to eliminate inter-pair warp divergence; map each pair to a warp (or CTA for large $W$) with anti-diagonal **register-only wavefront pipelining** passing $(M, I, D)$ and signal differences across lanes via `__shfl_up_sync` (zero global DP table materialization!), computing multiple cells per lane to amortize shuffles and stay within the register budget.
- **Checkable oracle:** Exact $O(L_b W)$ sequential DP per pair in float64; verify max relative error $<10^{-5}$ across all $B$ scalar costs (plus optional optimal-path checksum).
- **Transferability:**
  - *CUDA C++ / CUDA.jl:* Full transfer (`shfl_up_sync` works cleanly in both).
  - *Triton:* **Poor transfer**—Triton cannot express cycle-accurate warp-shuffle diagonal wavefront pipelines without bouncing through shared memory + block barriers every anti-diagonal.
  - *CPU C++ proxy:* **Low-to-Moderate.** On CPU, batching 8/16 equal-length pairs across SIMD lanes (outer-loop vectorization) is trivial and bypasses the intra-pair wavefront scheduling difficulty—unless $B$ is kept tiny (e.g., $B = 16$ very long pairs) to force intra-pair anti-diagonal SIMD.

---

### Seed 4: Nonlinear Threshold DAG Evaluation (Masked SpTRSV)
- **Simple statement:** Given a topologically ordered sparse DAG ($N = 5\times 10^5$ nodes, $E = 10^7$ edges with $u < v$, power-law in/out-degrees, non-trivial critical-path depth $D \approx 500$), edge weights $w_{uv}$, and node biases $b_v$, evaluate $x_v = \text{clip}\left(b_v + \sum_{u \to v} w_{uv} \cdot \tanh(x_u), -1, 1\right)$ for all $v$.
- **Disguising twist:** Structurally identical to **SpTRSV**, but the nonlinear `tanh` and `clip` completely block calling `cuSPARSE` or using linear-algebraic relaxation tricks (Jacobi/Chebyshev). Every exact dependency must be satisfied.
- **Obvious vs. expert schedule (est. gap: 8–35x):**
  - *Obvious:* Compute topological levels on CPU and launch $D=500$ separate GPU kernels (kernel-launch latency + global barrier starvation on narrow tail levels).
  - *Expert:* **Single-kernel synchronization-free DAG schedule** (Liu et al. style): store CSR + CSC views, maintain per-node atomic `remaining_deps` counters, use memory-ordered acquire/release atomics (`cuda::atomic` / `__threadfence()`), assign warps to high-fan-in nodes and single threads to low-fan-in nodes, and use a **deadlock-free persistent ready-queue** (crucial: naive static block assignment deadlocks on GPUs if consumer blocks occupy all SMs before producer blocks launch!).
- **Checkable oracle:** Exact single-threaded loop $v = 0 \dots N-1$ in float64; verify max absolute error $<10^{-5}$.
- **Transferability:**
  - *CUDA C++ / CUDA.jl:* Full transfer (CUDA C++ via `cuda::atomic` / PTX `ld.acquire`/`st.release`; CUDA.jl via `atomic_sub!` + `threadfence()` or inline PTX).
  - *Triton:* **Not expressible safely**—Triton lacks acquire-release spin-waiting semantics, forward-progress guarantees, and warp-level dynamic ready-queues.
  - *CPU C++ proxy:* **Moderate.** `std::atomic` ready-counters + work-stealing queues vs level-set OpenMP barriers still gives a 5–15x speedup, though CPUs do not suffer the GPU's non-preemptive CTA-occupancy deadlock trap.

---

### Seed 5: Variable-Radius Clustered Particle-to-Grid Spline Splatting
- **Simple statement:** Given $M = 2\times 10^6$ 3D particles $(p_k, v_k, r_k)$ with positions $p_k \in [0, 128)^3$, 4-channel payloads $v_k \in \mathbb{R}^4$, and integer support radii $r_k \in \{1, 2, 3, 4, 5, 6\}$ (where 25% of particles are densely clustered in 50 tiny hotspots and radii follow a skewed distribution), accumulate $G[x, :] \mathrel{+}= v_k \cdot \max(0, 1 - \|x - p_k\|/r_k)^2$ over all integer voxels $x$ within radius $r_k$.
- **Disguising twist:** Synthesizes **PIC current deposition**, **cuFINUFFT spreading**, and **3D Gaussian Splatting backward scatter** into 10 lines of math. The **variable radius $r_k$** ($3^3=27$ vs $13^3=2197$ voxels—an 81x work skew!) plus **hotspot clustering** simultaneously triggers warp divergence AND catastrophic L2 atomic contention.
- **Obvious vs. expert schedule (est. gap: 15–60x):**
  - *Obvious:* 1 thread per particle looping over the $(2r_k+1)^3$ bounding cube with global `atomicAdd` into $G$.
  - *Expert:* Morton Z-order spatial bin-sorting + splitting particles by radius class; for low/medium-density bins, stage padded grid tiles in shared memory (cuFINUFFT subproblem blocking) and flush once; for ultra-dense hotspots or large-$r_k$ particles, **invert scatter into gather** (assign warps/CTAs to output grid tiles pulling from the spatial cell list of touching particles—zero atomics!).
- **Checkable oracle:** Exact sequential float64 reference over all particles; verify grid relative $L_2$ error $<10^{-5}$ + exact sum-of-weights conservation check.
- **Transferability:**
  - *CUDA C++ / CUDA.jl:* Full transfer (Morton sort + hybrid scatter/gather + shared-memory privatization).
  - *Triton:* **High transfer for the gather-inverted schedule!** Once a lightweight binning pass maps particles to tiles, Triton *can* express the tile-centric gather kernel cleanly—making this a rare seed where discovering the algorithmic scatter-to-gather inversion unlocks Triton performance too.
  - *CPU C++ proxy:* **Very high fidelity.** Spatial binning + hybrid tile-privatized scatter vs gather inversion + SIMD across the inner $x$-loop directly reproduces a 10–35x gap.

---

### Seed 6: 200,000 Tiny Box-Constrained Quadratic Programs (Divergent Active-Set Batched Solves)
- **Simple statement:** Given $B = 200,000$ independent $12 \times 12$ symmetric positive-definite matrices $A_b$, vectors $c_b \in \mathbb{R}^{12}$, and box constraints $[l_b, u_b]$ (with heterogeneous conditioning so some problems converge in 1–2 active-set steps and 10% require 25–40 steps), find $x_b = \arg\min_{l_b \le x \le u_b} \frac{1}{2} x^T A_b x - c_b^T x$ to KKT residual $< 10^{-5}$.
- **Disguising twist:** Combines **batched tiny dense linear algebra** (MAGMA) with **stiff chemical kinetics warp divergence** (Curtis/Niemeyer). Naive 1-thread-per-QP spills the 144-float $A_b$ matrix into local DRAM AND suffers 10x warp-divergence tail stalls.
- **Obvious vs. expert schedule (est. gap: 15–50x):**
  - *Obvious:* 1 thread per QP storing $A_b$ in local arrays (massive local-memory spilling) and running projected Gauss-Seidel or active-set Newton until convergence (31 lanes idle waiting for the hardest QP in the warp).
  - *Expert:* Assign a **sub-warp** (e.g., 4 or 12 lanes) per QP so the entire $12 \times 12$ matrix stays strictly in **registers** (12 floats/lane for 12 lanes!) using `__shfl_sync` for inner products and Cholesky/LDL solves (zero local memory, zero shared memory!), combined with a **persistent work queue** so sub-warps immediately grab the next QP upon convergence.
- **Checkable oracle:** **Math-exact KKT verifier** (no fixed iteration path required!): since $A_b \succ 0$, the global optimum is unique—simply verify $l_b \le x_b \le u_b$ and $\|\text{clip}(x_b - (A_b x_b - c_b), l_b, u_b) - x_b\|_\infty < 10^{-5}$ in float64!
- **Transferability:**
  - *CUDA C++ / CUDA.jl:* Full transfer (register-distributed sub-warp matrix + warp shuffles + persistent atomic counter).
  - *Triton:* **Poor transfer**—Triton cannot distribute a $12 \times 12$ matrix across sub-warp registers with independent per-QP early-exit compaction; block-level Triton runs all problems in a tile to the worst-case iteration count.
  - *CPU C++ proxy:* **Moderate.** Multi-core scalar CPU has no warp divergence across cores, *unless* the optimizer targets peak AVX-512/NEON throughput by AoSoA-packing 8/16 QPs across SIMD lanes with active-lane compaction—which cleanly mirrors the GPU divergence problem!

---

### Seed 7: Multi-Species Cutoff Pairwise Force + Exact Radial Histogram with Newton Symmetry
- **Simple statement:** Given $N = 200,000$ 3D particles with positions $r_i \in [0, L)^3$ (periodic box) and species $s_i \in \{0 \dots 7\}$, for every unordered pair $(i, j)$ with $0 < d_{ij} = \|r_i - r_j\|_{\text{periodic}} < r_c$, evaluate a species-indexed rational force law $f_{ij} = \phi(s_i, s_j, d_{ij})(r_i - r_j)$, accumulating $+f_{ij}$ onto $F[i]$ and $-f_{ij}$ onto $F[j]$, and increment an integer histogram `H[s_i, s_j, floor(d_ij / dr)]` (64 radial bins).
- **Disguising twist:** Clean 10-line $O(N^2)$ specification, but fusing the **species-pair radial histogram** with **Newton's 3rd law symmetric force accumulation** forces agents to solve spatial indexing, half-shell race avoidance, cluster-pair register reuse, AND histogram atomic contention all at once.
- **Obvious vs. expert schedule (est. gap: 20–80x over naive cell-list; >1000x over $O(N^2)$):**
  - *Obvious:* Simple uniform cell list with 1 thread per particle evaluating all 27 neighbor cells (2x redundant work, random global reads, divergent distance checks, and global `atomicAdd` into `H`).
  - *Expert:* Morton-sort particles into spatial clusters of 4 or 8 (**GROMACS $N \times M$ cluster pair-list**), prune cluster pairs via bounding boxes, evaluate $4 \times 8$ tiles cooperatively in a warp using register shuffles for force reduction (exploiting Newton's 3rd law via half-shell cluster pairing without per-pair global races), and privatize `H` in shared memory.
- **Checkable oracle:** Reference cell-list float64 computation; verify forces match within $10^{-5}$, exact Newton conservation $\|\sum_i F[i]\|_2 < 10^{-4}$, and exact integer match on `H` (with tiny-epsilon boundary tolerance).
- **Transferability:**
  - *CUDA C++ / CUDA.jl:* Full transfer.
  - *Triton:* **Partial-to-Good transfer**—after building cluster pair-lists, Triton can express dense $N \times M$ tile force loops, though register-shuffle Newton-3rd-law reduction and privatized shared-memory histograms remain awkward.
  - *CPU C++ proxy:* **Very high fidelity.** GROMACS's $N \times M$ cluster pair-list was explicitly co-designed for AVX2/AVX-512 SIMD + multi-core Newton symmetry and thread-local histogram reduction.

---

### Seed 8: Batched Asymmetric Exact 3D Spatial Tree Aggregation
- **Simple statement:** Given a static pre-built 3D BVH (binary bounding-box tree) over $N = 500,000$ weighted points and $Q = 1,000,000$ unordered spherical range queries $(c_q, R_q)$ whose radii follow a Zipfian distribution (some touch 1 leaf, some touch 5,000 leaves), compute for each query the exact count and weighted sum of points inside $\|p - c_q\| \le R_q$.
- **Disguising twist:** Strips away all graphics/ray-tracing and astrophysics/Barnes-Hut jargon into a pure exact geometric query, while preserving **severe stack-based traversal divergence**, **pointer-chasing latency**, and **huge tail stragglers** from large-radius spheres.
- **Obvious vs. expert schedule (est. gap: 10–40x):**
  - *Obvious:* 1 thread per query with a 64-entry local traversal stack (local-memory stack spills, uncoalesced random tree loads, and 31 lanes idling whenever 1 lane gets a large-radius sphere).
  - *Expert:* Sort queries by Morton code of $c_q$ and quantized $\log_2 R_q$ for spatial+depth coherence; cache upper BVH levels in shared memory or use stackless parent/rope pointers; use **persistent threads + dynamic subtree splitting** (when a query spans both children of a deep large-overlap node, push subtrees to a shared/global worklist so idle warps help drain huge spheres).
- **Checkable oracle:** Exact CPU BVH reference; **bit-exact** integer counts and float64 weighted sums within $10^{-6}$.
- **Transferability:**
  - *CUDA C++ / CUDA.jl:* Full transfer (shared-memory stacks, warp-ballot work splitting, persistent queues).
  - *Triton:* **Not practically expressible**—dynamic tree traversal with per-lane stacks and warp-level subtree splitting falls completely outside Triton's tile-based IR.
  - *CPU C++ proxy:* **Low-to-Moderate.** Independent CPU cores don't suffer 32-wide SIMT warp divergence and hold traversal stacks in L1 cache; however, query Morton sorting (L2/L3 cache locality) + work-stealing for giant spheres still yields a real 5–10x CPU speedup.

---

### Seed 9: Fused Variable-Length Delta Bitstream Decode, Prefix Reconstruct & Filtered Aggregate
- **Simple statement:** Given a single contiguous bit-packed byte stream encoding $10^8$ records `(delta_timestamp, key, value)` where `delta_timestamp` and `value` use a fixed canonical prefix code (e.g., Elias-gamma or static canonical Huffman with max code length 12) and `key` is a 10-bit integer (with a coarse sync checkpoint every 8,192 bits, or unindexed for the hard variant), decode all records, reconstruct cumulative timestamps $T_i = \sum_{j \le i} \Delta t_j$, filter records where $T_{\text{lo}} \le T_i \le T_{\text{hi}}$, and output the per-key sum `agg[key]` (1,024 bins).
- **Disguising twist:** Looks like a database/ETL scan rather than a scientific kernel. Combines **bit-level sequential decoding**, **cross-chunk cumulative prefix stitching**, **irregular filter compaction**, and **skewed keyed aggregation**—and forbids materializing the $10^8$ decoded records to global DRAM if you want peak throughput.
- **Obvious vs. expert schedule (est. gap: 15–60x):**
  - *Obvious:* Multi-pass pipeline: decode chunks serially (1 thread per 8,192-bit chunk) writing decoded arrays to global memory, run global prefix sum on timestamps, then filter + global `atomicAdd` into `agg[key]` (3–4x global memory amplification + uncoalesced bit reads + atomic contention).
  - *Expert:* Single-pass fused kernel: coalesced 128-bit `uint4` loads into shared memory; bank-conflict-free shared-memory **lookup-table (LUT) multi-bit decoding**; **decoupled look-back** across blocks to stitch cumulative timestamps on the fly without writing decoded records to DRAM (plus speculative self-synchronization in the unindexed variant); privatized shared-memory `agg[1024]` accumulation per CTA.
- **Checkable oracle:** 25-line sequential bit-reader in C++; **bit-exact** integer output for all 1,024 bins!
- **Transferability:**
  - *CUDA C++ / CUDA.jl:* Full transfer (bit-manipulation, shared-memory LUTs, decoupled look-back).
  - *Triton:* **Poor transfer**—variable-trip-count bit-shifting decoders, shared-memory LUTs, and cross-block decoupled look-back are largely inexpressible or severely penalized in Triton.
  - *CPU C++ proxy:* **Moderate-to-High.** Chunked LUT decoding + BMI2/bit-buffer registers + fused on-the-fly prefix stitching & thread-local aggregation (zero DRAM materialization) still gives a 10–30x gap over naive bit-by-bit decode + materialized filter.

---

### Seed 10: Jagged-Bucket Streaming Top-$K$ with Deterministic Tie-Breaking
- **Simple statement:** Given $S = 50,000$ contiguous variable-length segments packed in a flat array (total $N = 5 \times 10^7$ `(float score, uint32 id)` pairs, segment lengths following a Zipfian distribution from $L=4$ to $L=500,000$), return for every segment the exact top $K = 32$ pairs ordered by descending `score`, breaking ties by ascending `id`.
- **Disguising twist:** Combines **skewed segmented workloads** (Hou et al.) with **register-only $k$-selection** (`WarpSelect`). Calling a full segmented radix sort does wasted $O(N \log N)$ global-memory passes, while naive block-per-segment stalls on the 500k-element segments and wastes 95% of threads on 4-element segments.
- **Obvious vs. expert schedule (est. gap: 10–40x):**
  - *Obvious:* Global `sort_by_key` on `(seg_id, score, id)` (multiple DRAM passes) or 1 thread/block per segment maintaining a shared-memory heap (bank conflicts + catastrophic load imbalance).
  - *Expert:* Multi-tier length-binned schedule: tiny segments ($L \le 32$) solved via in-register bitonic/forgetful selection; medium segments ($32 < L \le 8192$) solved by 1 warp running register-resident **WarpSelect** (per-lane thread queue + warp-shuffle bitonic merge, zero shared-memory traffic); huge segments ($L > 8192$) split across multiple CTAs running `WarpSelect` followed by a tiny second-stage merge of block top-32s.
- **Checkable oracle:** Exact reference using `std::partial_sort` per segment; **bit-exact** match on all $S \times 32$ `(score, id)` pairs.
- **Transferability:**
  - *CUDA C++ / CUDA.jl:* Full transfer (`shfl_xor_sync` bitonic networks + multi-tier dispatch).
  - *Triton:* **Poor transfer**—Triton cannot express register-resident `WarpSelect` via warp-shuffle bitonic merges or heterogeneous multi-tier segment dispatch inside one kernel.
  - *CPU C++ proxy:* **Moderate.** OpenMP load-balanced splitting of huge segments + SIMD bitonic / radix-select vs naive full sort maintains a 10–25x gap, though a simple L1-cached min-heap is much easier to write on CPU than a register-only warp queue on GPU.

---

### Seed 11: Weighted Directed/Undirected Triangle Contraction on Power-Law Graphs
- **Simple statement:** Given an undirected power-law graph in CSR format ($V = 2 \times 10^5$, $E = 5 \times 10^6$, sorted neighbor lists) with float edge weights $w_e$, compute for every vertex $u$ the weighted triangle participation $T[u] = \sum_{\{u,v,w\} \in \Delta} w_{uv} \cdot w_{vw} \cdot w_{uw}$.
- **Disguising twist:** Unlike unweighted triangle counting, **edge weights** forbid bitset-`popcount` shortcuts (you must fetch all three edge weights for every matched common neighbor $w$), AND computing **per-vertex totals $T[u]$** requires attributing each found triangle's product back to all three vertices $(u, v, w)$—adding hub atomic contention on top of power-law set-intersection load imbalance!
- **Obvious vs. expert schedule (est. gap: 15–60x):**
  - *Obvious:* 1 thread per edge running a two-pointer merge over the full undirected adjacency lists and `atomicAdd`ing to $T[u], T[v], T[w]$.
  - *Expert:* Preprocess into a **degree-oriented DAG** ($d(u) < d(v)$, cutting asymptotic work from $O(E \cdot d_{\max})$ to $O(E^{3/2})$ while keeping edge weights aligned), dispatch **adaptive intersection** per edge (warp-cooperative binary search when $d(v) \ll d(u)$, shared-memory hash-set / merge-path when degrees are similar), accumulate $T[u]$ and $T[v]$ locally in registers across the entire edge intersection (only 1 atomic per endpoint per edge!), and warp-aggregate updates to $T[w]$.
- **Checkable oracle:** Reference degree-oriented CPU sorted merge in float64; relative error $<10^{-5}$ per vertex + exact global identity $\sum_u T[u] = 3 \times \text{total weighted triangle sum}$.
- **Transferability:**
  - *CUDA C++ / CUDA.jl:* Full transfer.
  - *Triton:* **Poor transfer**—adaptive warp-level sorted list intersection, shared-memory hash-sets, and sub-warp dynamic work partitioning are outside Triton's tile paradigm.
  - *CPU C++ proxy:* **Very high fidelity.** Degree-orientation + adaptive galloping/binary-search vs SIMD sorted intersection + thread-local accumulation of $T[u]$ produces a 20–50x gap on CPU as well.

---

### Seed 12: Porous-Media In-Place Multi-State Streaming-Collision Update
- **Simple statement:** On a $256^3$ 3D voxel grid where 60% of voxels are static solid obstacles (complex porous geometry) and 40% are fluid, each fluid voxel holds 19 float values $f_0 \dots f_{18}$ corresponding to the D3Q19 discrete velocity directions. Advance $T = 20$ steps where each step computes local nonlinear relaxation from the 19 values and shifts each $f_d$ to its neighbor in direction $d$ (reversing direction $d \to \bar{d}$ if the neighbor is solid).
- **Disguising twist:** Combines **D3Q19 LBM register pressure + in-place streaming** with **60% porous sparse geometry**. A dense double-buffered 3D kernel wastes 60% of DRAM bandwidth on solid voxels and uses 2x memory; a naive fluid-only indirect pointer list destroys memory coalescing!
- **Obvious vs. expert schedule (est. gap: 6–25x):**
  - *Obvious:* Dense 3D A-B double-buffered AoS kernel checking `if (!is_solid)` per voxel (wasted bandwidth on solid regions, uncoalesced AoS loads, 2x memory footprint, and register spills from holding equilibrium arrays).
  - *Expert:* **Block-sparse tile compression** (store only active $8^3$ tiles containing at least one fluid voxel in SoA layout, preserving full warp coalescing while skipping pure-solid regions) + **in-place Esoteric Pull / AA-pattern streaming** (halving VRAM footprint and cutting global traffic) + on-the-fly equilibrium moment recomputation to prevent register spilling + branchless bounce-back.
- **Checkable oracle:** Simple dense double-buffered 3D float64 reference loop; verify relative error $<10^{-5}$ on all fluid voxels + exact global mass conservation $\sum_{\text{fluid}, d} f_d = \text{const}$.
- **Transferability:**
  - *CUDA C++ / CUDA.jl:* Full transfer.
  - *Triton:* **Good transfer!** Because active $8^3$ tiles have a regular SoA inner layout, Triton *can* express a competitive tile-compressed kernel—making Seed 12 (alongside Seeds 2, 5, and 7) ideal for testing Triton agents on register pressure, recomputation, and sparse-tile data layouts, even though Esoteric Twist's odd/even index permutations remain trickier in Triton.
  - *CPU C++ proxy:* **Very high fidelity.** Active-block AoSoA compression, in-place AA/Esoteric streaming to stay within DRAM/LLC bandwidth, and 19-state SIMD register spilling transfer almost directly.

---

## Summary Comparison Matrix of the 12 Benchmark Seeds

| # | Seed Name | Primary Hardware Bottlenecks | Est. Gap (Naive->Expert) | CUDA C++ | CUDA.jl | Triton Expressibility | CPU C++ Proxy Fidelity |
| :- | :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| 1 | Budget-Capped Power-Law Redistribution | Power-law skew, intra-row prefix cutoff, hub atomics | 10–40x | Full | Full | Poor (exposes ceiling) | Moderate–High |
| 2 | 3D Heterogeneous Elastic-PML Stencil | Register cliff (9 fields), 3.5D temporal blocking | 6–20x | Full | Full | Partial (no 3D reg queue) | **Very High** |
| 3 | Banded Derivative-Aware Affine Alignment | Anti-diagonal wavefront, 3-state DP, length skew | 15–50x | Full | Full | Poor (no warp-shfl pipe) | Low–Moderate |
| 4 | Nonlinear Threshold DAG Evaluation | Sync-free DAG deps, memory ordering, CTA deadlock | 8–35x | Full | Full | Not safely expressible | Moderate |
| 5 | Variable-Radius Clustered Spline Splatting | 81x work skew, hotspot atomics, scatter->gather | 15–60x | Full | Full | **Good (via gather)** | **Very High** |
| 6 | 200k Tiny Box-Constrained QPs | Sub-warp register matrix, iteration divergence | 15–50x | Full | Full | Poor (no sub-warp exit) | Moderate (via SIMD) |
| 7 | Multi-Species Cutoff Force + RDF Histogram | Spatial cluster-lists, Newton 3rd law, histogram | 20–80x | Full | Full | Partial–Good (cluster) | **Very High** |
| 8 | Batched Asymmetric 3D BVH Range Query | Tree divergence, stack spill, subtree splitting | 10–40x | Full | Full | Not expressible | Low–Moderate |
| 9 | Fused Bitstream Decode-Prefix-Aggregate | Bit-level deps, decoupled look-back, zero-spill | 15–60x | Full | Full | Poor | Moderate–High |
| 10 | Jagged-Bucket Streaming Top-$K$ | Zipfian segments, register-only WarpSelect | 10–40x | Full | Full | Poor (no WarpSelect) | Moderate |
| 11 | Weighted Triangle Contraction | Power-law set intersection, DAG orient, atomics | 15–60x | Full | Full | Poor | **Very High** |
| 12 | Porous-Media In-Place Multi-State LBM | Bandwidth wall, register pressure, sparse tiles | 6–25x | Full | Full | **Good (tile-sparse)** | **Very High** |

### Recommended Core Portfolio (If Picking 3–4 Seeds First)
- **If optimizing for CPU-proxy fidelity now + seamless GPU transfer later across CUDA C++ / CUDA.jl / Triton:** Start with **Seed 2** (register pressure + temporal blocking), **Seed 5** (scatter-to-gather algorithmic inversion + hotspot contention), and **Seed 12** (bandwidth + sparse-tile layout + in-place streaming).
- **If specifically targeting the hard irregular/dependency frontier that separates true GPU systems engineering from pattern-matching (CUDA C++ / CUDA.jl):** Add **Seed 1** (power-law merge-path + stateful cutoff), **Seed 6** (sub-warp register-resident linear algebra + persistent compaction), and **Seed 11** (degree-oriented adaptive set intersection).
