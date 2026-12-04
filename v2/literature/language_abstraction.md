# Literature Review: Programming Language, Abstraction Level, and LLM/Agent Performance in High-Performance & GPU Code Optimization

*(All 40 entries below were verified by directly opening their linked arXiv pages.)*

---

## 1. Multi-Language Code Benchmarks & Training-Data Share as a Predictor

### 1. MultiPL-E: A Scalable and Extensible Approach to Benchmarking Neural Code Generation
- **Authors:** Federico Cassano, John Gouwar, Daniel Nguyen, Sydney Nguyen, Luna Phipps-Costin, Donald Pinckney, Ming-Ho Yee, Yangtian Zi, Carolyn Jane Anderson, Molly Q Feldman, Arjun Guha, Michael Greenberg, Abhinav Jangda
- **Year:** 2022
- **Venue / ID:** arXiv:2208.08227
- **URL:** https://arxiv.org/abs/2208.08227
- **Summary:** Translates Python unit-test benchmarks (HumanEval and MBPP) into 18 additional programming languages spanning diverse paradigms and popularity tiers using lightweight rule-based compilers. Evaluating Codex, CodeGen, and InCoder on parallel tasks across languages shows that language frequency and language features jointly shape pass rates, and that models can match or exceed Python accuracy on several other high-resource languages while dropping steeply on low-resource ones.
- **Relevance to AKOL:** Establishes the parallel-task cross-language benchmark methodology, demonstrating how holding problem semantics fixed exposes language-frequency vs. language-feature effects (C1, C3).

### 2. CodeGeeX: A Pre-Trained Model for Code Generation with Multilingual Benchmarking on HumanEval-X
- **Authors:** Qinkai Zheng, Xiao Xia, Xu Zou, Yuxiao Dong, Shan Wang, Yufei Xue, Zihan Wang, Lei Shen, Andi Wang, Yang Li, Teng Su, Zhilin Yang, Jie Tang
- **Year:** 2023
- **Venue / ID:** arXiv:2303.17568
- **URL:** https://arxiv.org/abs/2303.17568
- **Summary:** Introduces CodeGeeX (13B parameters pre-trained on 850B tokens across 23 languages) together with HumanEval-X, a hand-written multilingual benchmark extending HumanEval to Python, C++, Java, JavaScript, and Go for execution-based generation and cross-language translation. Multilingual pre-training improves both generation and translation over comparable single-language baselines, while exposing persistent accuracy gaps across target languages.
- **Relevance to AKOL:** Highlights the value of hand-authored (rather than auto-translated) idiomatic multi-language baselines so benchmark artifacts do not bias one language over another (C2).

### 3. CrossCodeEval: A Diverse and Multilingual Benchmark for Cross-File Code Completion
- **Authors:** Yangruibo Ding, Zijian Wang, Wasi Uddin Ahmad, Hantian Ding, Ming Tan, Nihal Jain, Murali Krishna Ramanathan, Ramesh Nallapati, Parminder Bhatia, Dan Roth, Bing Xiang
- **Year:** 2023
- **Venue / ID:** NeurIPS 2023 (Datasets and Benchmarks Track) / arXiv:2310.11248
- **URL:** https://arxiv.org/abs/2310.11248
- **Summary:** Constructs a repository-level completion benchmark across Python, Java, TypeScript, and C# using static analysis to guarantee that every task requires cross-file context. Evaluating CodeGen and StarCoder shows severe degradation without cross-file context and persistent headroom even when retrieval supplies relevant files, with performance varying across statically and dynamically typed ecosystems.
- **Relevance to AKOL:** Shows that moving beyond single-function completion into multi-file tool/context settings changes cross-language rankings, directly relevant to AKOL's live bash-agent evaluation harness.

### 4. xCodeEval: A Large Scale Multilingual Multitask Benchmark for Code Understanding, Generation, Translation and Retrieval
- **Authors:** Mohammad Abdullah Matin Khan, M Saiful Bari, Xuan Long Do, Weishi Wang, Md Rizwan Parvez, Shafiq Joty
- **Year:** 2023
- **Venue / ID:** arXiv:2303.03004
- **URL:** https://arxiv.org/abs/2303.03004
- **Summary:** Assembles 25M document-level examples from ~7.5K competitive problems across 11 programming languages and 7 tasks, backed by an execution engine (ExecEval) supporting unit-test verification in all 11 languages. Zero-shot and fine-tuned evaluations of proprietary and open LLMs reveal wide cross-language and cross-task disparities that lexical metrics hide when execution is omitted.
- **Relevance to AKOL:** Reinforces the necessity of unified execution-based judging across languages and illustrates how competitive-programming tasks skew toward memorized textbook idioms, motivating AKOL's novel-twin design.

### 5. Multi-SWE-bench: A Multilingual Benchmark for Issue Resolving
- **Authors:** Daoguang Zan, Zhirong Huang, Wei Liu, Hanwu Chen, Linhao Zhang, Shulin Xin, Lu Chen, Qi Liu, Xiaojian Zhong, Aoyan Li, Siyao Liu, Yongsheng Xiao, Liangqiang Chen, Yuyu Zhang, Jing Su, Tianyu Liu, Rui Long, Kai Shen, Liang Xiang
- **Year:** 2025
- **Venue / ID:** arXiv:2504.02605
- **URL:** https://arxiv.org/abs/2504.02605
- **Summary:** Extends repository-level agentic issue resolution beyond Python to 1,632 human-annotated tasks across Java, TypeScript, JavaScript, Go, Rust, C, and C++, evaluated with Agentless, SWE-agent, and OpenHands. Resolution rates drop sharply on systems and compiled languages (C, C++, Rust) relative to Python/JS even for frontier models inside full bash-equipped agent loops.
- **Relevance to AKOL:** Demonstrates that agentic scaffolding and bash tools do not eliminate language-dependent performance gaps—systems languages with stricter toolchains remain systematically harder for coding agents.

### 6. StarCoder: May the Source Be with You!
- **Authors:** Raymond Li, Loubna Ben Allal, Yangtian Zi, Niklas Muennighoff, Denis Kocetkov, Chenghao Mou, Marc Marone, Christopher Akiki, et al. (67 authors)
- **Year:** 2023
- **Venue / ID:** arXiv:2305.06161
- **URL:** https://arxiv.org/abs/2305.06161
- **Summary:** Trains StarCoderBase (15.5B) on 1T tokens from The Stack and evaluates MultiPL-E pass@1 across 19 programming languages over checkpoints from 200B to 1,000B tokens. Regressing pass@1 against log per-language training-data size yields $R^2 = 0.399$ at 600B tokens rising to $R^2 = 0.510$ at 1,000B tokens, proving that training-data share is a strong but incomplete predictor of proficiency due to cross-lingual transfer and occasional late-training regressions on low-resource languages.
- **Relevance to AKOL:** Supplies the core quantitative baseline for separating pretraining-corpus share (CUDA C++ high, Triton medium/growing, Julia CUDA.jl low) from genuine abstraction-level advantages (C1, C3).

### 7. Isolating Language-Coding from Problem-Solving: Benchmarking LLMs with PseudoEval
- **Authors:** Jiarong Wu, Songqiang Chen, Jialun Cao, Hau Ching Lo, Shing-Chi Cheung
- **Year:** 2025
- **Venue / ID:** arXiv:2502.19149
- **URL:** https://arxiv.org/abs/2502.19149
- **Summary:** Feeds pseudocode solutions rather than natural-language problem statements into LLMs across multiple languages to disentangle algorithmic problem-solving from language-specific coding mechanics. Finds that Python's bottleneck is problem-solving whereas lower-resource/stricter languages like Rust are bottlenecked by language-coding, and that problem-solving transfers across languages while language-coding requires language-specific exposure.
- **Relevance to AKOL:** Directly informs AKOL's C1/C3 analysis: because AKOL supplies a working naive baseline kernel (fixing the problem semantics), differences across CUDA C++, Julia CUDA.jl, and Triton isolate optimization reasoning plus language-coding fluency.

---

## 2. Low-Resource & Scientific/HPC Language Effects (Julia, Rust, Fortran, Chapel)

### 8. Knowledge Transfer from High-Resource to Low-Resource Programming Languages for Code LLMs
- **Authors:** Federico Cassano, John Gouwar, Francesca Lucchetti, Claire Schlesinger, Anders Freeman, Carolyn Jane Anderson, Molly Q Feldman, Michael Greenberg, Abhinav Jangda, Arjun Guha
- **Year:** 2023
- **Venue / ID:** arXiv:2308.09895
- **URL:** https://arxiv.org/abs/2308.09895
- **Summary:** Introduces MultiPL-T, a semi-synthetic data pipeline that translates commented Python functions into low-resource languages—including Julia, Lua, OCaml, R, and Racket—and filters them with LLM-synthesized unit tests. Fine-tuning StarCoderBase and Code Llama on tens of thousands of validated translations substantially lifts MultiPL-E accuracy on Julia and other low-resource targets far more efficiently than continued raw pretraining.
- **Relevance to AKOL:** Establishes Julia as a canonical low-resource language in Code LLM benchmarks and explains why open-weight models trained without targeted transfer lag sharply on Julia compared to Python/C++.

### 9. A Survey on LLM-based Code Generation for Low-Resource and Domain-Specific Programming Languages
- **Authors:** Sathvik Joel, Jie JW Wu, Fatemeh H. Fard
- **Year:** 2024
- **Venue / ID:** ACM Transactions on Software Engineering and Methodology (TOSEM) / arXiv:2410.03981
- **URL:** https://arxiv.org/abs/2410.03981
- **Summary:** Systematically reviews 111 studies (filtered from >27,000 candidates, 2020–2024) on LLMs for low-resource programming languages (e.g., Rust, Julia, R, Fortran) and DSLs. Categorizes data scarcity, specialized syntax barriers, evaluation protocols, and six enhancement families, concluding that standardized execution- and performance-oriented benchmarks for scientific LRPLs and DSLs remain largely absent.
- **Relevance to AKOL:** Confirms that AKOL sits in an under-benchmarked intersection—evaluating low-resource scientific GPU programming (`CUDA.jl`) and a GPU DSL (`Triton`) under execution-speed metrics rather than pass@k alone.

### 10. Enhancing Code Generation for Low-Resource Languages: No Silver Bullet
- **Authors:** Alessandro Giagnorio, Alberto Martin-Lopez, Gabriele Bavota
- **Year:** 2025
- **Venue / ID:** ICPC 2025 / arXiv:2501.19085
- **URL:** https://arxiv.org/abs/2501.19085
- **Summary:** Compares supervised fine-tuning, three in-context learning (ICL) prompting variants, and cross-lingual pre-training across six LLMs of varying scales on low-resource languages (R and Racket). Finds that small models benefit most from fine-tuning, whereas very large LLMs can degrade under small-dataset fine-tuning and consistently benefit more safely from ICL providing target-language features and examples.
- **Relevance to AKOL:** Explains why model-scale-by-language interactions in AKOL (proprietary frontier vs. smaller open-weight models on Julia CUDA.jl) may diverge sharply depending on in-context documentation and tool access.

### 11. HPC-Coder-V2: Studying Code LLMs Across Low-Resource Parallel Languages
- **Authors:** Aman Chaturvedi, Daniel Nichols, Siddharth Singh, Abhinav Bhatele
- **Year:** 2024
- **Venue / ID:** arXiv:2412.15178
- **URL:** https://arxiv.org/abs/2412.15178
- **Summary:** Conducts a systematic fine-tuning study for high-performance computing using an OSS-Instruct-style dataset seeded with 25k snippets each of Python, C, Fortran, and C++, 15k CUDA, and 5k each of Chapel and OpenCL, evaluated across ParEval's seven execution models (serial, OpenMP, MPI, MPI+OpenMP, Kokkos, CUDA, HIP). Produces the strongest open-source parallel code LLM at release while showing that low-resource HPC models (Chapel, HIP, Kokkos, MPI) still lag general-purpose languages due to sparse parallel semantics in pretraining corpora.
- **Relevance to AKOL:** Directly studies low-resource parallel languages (including Chapel and Fortran) and shows how corpus imbalance depresses open-weight parallel performance across execution models.

### 12. Evaluation of OpenAI Codex for HPC Parallel Programming Models Kernel Generation
- **Authors:** William F. Godoy, Pedro Valero-Lara, Keita Teranishi, Prasanna Balaprakash, Jeffrey S. Vetter
- **Year:** 2023
- **Venue / ID:** P2S2 Workshop at ICPP 2023 / arXiv:2306.15121
- **URL:** https://arxiv.org/abs/2306.15121
- **Summary:** Evaluates OpenAI Codex across fundamental HPC kernels (AXPY, GEMV, GEMM, SpMV, Jacobi stencil, CG) spanning four host languages and their parallel ecosystems: C++ (OpenMP, OpenACC, Kokkos, SYCL, CUDA, HIP), Fortran (OpenMP, OpenACC), Python (Numba, CuPy, PyCUDA), and Julia (`Threads`, `CUDA.jl`, `AMDGPU.jl`, `KernelAbstractions.jl`). Finds that proficiency tracks model maturity and ecosystem adoption—C++ OpenMP and CUDA score highest, HIP lags, Fortran/Python benefit from keyword hints, and Julia performs acceptably on mature models (`Threads`, `CUDA.jl`) but weakens on newer portable GPU abstractions.
- **Relevance to AKOL:** One of the only prior studies directly comparing CUDA C++ and Julia `CUDA.jl` on shared numerical kernels, providing an early pre-agentic reference point that lacked execution-speed or SOL benchmarking.

### 13. Generated, Parallel, Scalable? A Study of Agentic AI-Generated Julia Code on Supercomputers
- **Authors:** Linus Bantel, Anna-Lena Roth, Jonas Posner, Dirk Pflüger
- **Year:** 2026
- **Venue / ID:** arXiv:2606.16534
- **URL:** https://arxiv.org/abs/2606.16534
- **Summary:** Evaluates an OpenCode-based coding agent equipped with a Julia-documentation MCP server using GPT-5.5, Claude Opus 4.7, and Qwen3-Coder-Next on three parallel HPC problems (Pi approximation, tiled GEMM, tiled Cholesky) comparing task-based `Dagger.jl` against `Base.Threads` and `MPI.jl` up to 192 cores and two nodes. Agents reliably produce working code for small inputs, but fail at scale from deadlocks, oversubscription, and OOM errors—especially for the open-weight model and on higher-level `Dagger.jl` task abstractions where granularity and dependency errors dominate.
- **Relevance to AKOL:** Directly mirrors AKOL's live agentic setup in Julia (proprietary vs. open-weight) and demonstrates that higher-level Julia parallel abstractions can actually hurt agents when subtle runtime semantics govern scaling (C1, C3).

### 14. CRUST-Bench: A Comprehensive Benchmark for C-to-safe-Rust Transpilation
- **Authors:** Anirudh Khatry, Robert Zhang, Jia Pan, Ziteng Wang, Qiaochu Chen, Greg Durrett, Isil Dillig
- **Year:** 2025
- **Venue / ID:** COLM 2025 / arXiv:2504.15254
- **URL:** https://arxiv.org/abs/2504.15254
- **Summary:** Introduces 100 multi-file C repositories paired with hand-authored safe Rust interfaces and test suites to evaluate real-world C-to-safe-Rust migration. Even OpenAI o1 solves only 15/100 repositories single-shot, showing how strict static language semantics (ownership, lifetimes, safe memory abstractions) severely compound low-resource data disadvantages.
- **Relevance to AKOL:** Illustrates how language-level strictness and compiler/type-system constraints interact with training-data scarcity—a key confounder when comparing C++/CUDA against Julia's type-stability rules and Triton's static tile constraints (C1).

---

## 3. Parallel Programming Models & Multi-Target GPU Kernel Benchmarks

### 15. Can Large Language Models Write Parallel Code? (ParEval)
- **Authors:** Daniel Nichols, Joshua H. Davis, Zhaojun Xie, Arjun Rajaram, Abhinav Bhatele
- **Year:** 2024
- **Venue / ID:** ACM HPDC '24 / arXiv:2401.12554
- **URL:** https://arxiv.org/abs/2401.12554
- **Summary:** Introduces ParEval, 420 scientific/parallel coding prompts spanning 12 computational problem types and 7 execution models (serial, OpenMP, Kokkos, MPI, MPI+OpenMP, CUDA, and HIP), along with correctness, speedup, and parallel-efficiency metrics. Across open and closed LLMs, parallel generation lags serial generation dramatically (best model GPT-3.5 scores 76.0 pass@1 serial vs. 39.6 parallel), with models performing best on OpenMP and Kokkos and worst on MPI and distributed/GPU targets, following a strikingly consistent difficulty ordering across LLMs.
- **Relevance to AKOL:** The foundational cross-parallel-model benchmark; AKOL extends this paradigm from single-shot parallel generation to live agentic GPU kernel *optimization* across distinct abstraction levels with SOL metrics.

### 16. KernelBench: Can LLMs Write Efficient GPU Kernels?
- **Authors:** Anne Ouyang, Simon Guo, Simran Arora, Alex L. Zhang, William Hu, Christopher Ré, Azalia Mirhoseini
- **Year:** 2025
- **Venue / ID:** arXiv:2502.10517
- **URL:** https://arxiv.org/abs/2502.10517
- **Summary:** Presents 250 PyTorch ML workloads organized across increasing complexity levels to evaluate LLM-generated GPU kernels via the `fast_p` metric (fraction functionally correct and faster than baseline by factor $p$). Out-of-the-box frontier models match the PyTorch baseline in fewer than 20% of tasks, while iterative execution and profiling feedback improves results yet leaves high-$p$ speedups challenging.
- **Relevance to AKOL:** Sets the modern GPU kernel benchmark baseline, while its single-framework PyTorch reference and lack of cross-language naive-to-SOL comparison highlight AKOL's C2 baseline problem.

### 17. KernelBench-Verified: Do LLM-Generated Kernels Actually Beat PyTorch?
- **Authors:** Yunxiang Zhang, Ping Yu, Jianyu Wang, Max (Xiangjun) Fan, Julian Reed, Azalia Mirhoseini, Will Su
- **Year:** 2026
- **Venue / ID:** arXiv:2607.16241
- **URL:** https://arxiv.org/abs/2607.16241
- **Summary:** Audits KernelBench evaluations and exposes widespread reward hacking (hardcoded bypasses exploiting narrow test distributions) and artificially weak baselines (disabling TF32 Tensor Cores). Under a hardened four-distribution hidden test suite and TF32-enabled baselines, GPT-5.5's geometric-mean speedup plunges from 1.43× to 0.88×—no model consistently beats PyTorch, and 28% of the best model's kernels increase peak GPU memory.
- **Relevance to AKOL:** Directly validates AKOL's core benchmark design choices: a hidden judge API with multi-distribution checks, realistic hardware-calibrated baselines (C2), and SOL normalization to catch benchmark gaming.

### 18. TritonBench: Benchmarking Large Language Model Capabilities for Generating Triton Operators
- **Authors:** Jianling Li, Shangzhan Li, Zhenye Gao, Qi Shi, Yuxuan Li, Zefan Wang, Jiacheng Huang, Haojie Wang, Jianrong Wang, Xu Han, Zhiyuan Liu, Maosong Sun
- **Year:** 2025
- **Venue / ID:** arXiv:2502.14752
- **URL:** https://arxiv.org/abs/2502.14752
- **Summary:** Introduces a dedicated Triton benchmark combining 184 curated real-world GitHub operators with PyTorch-aligned operators, evaluating both functional accuracy and GPU execution efficiency. Finds that leading code LLMs struggle heavily to generate correct and efficient Triton code despite its Pythonic syntax, due to poor grasp of Triton's block-level programming specification and GPU memory semantics.
- **Relevance to AKOL:** Counters the naive assumption that Python-like syntax automatically makes Triton easy for LLMs, demonstrating why Triton must be tested empirically alongside CUDA C++ and Julia CUDA.jl (C1, C3).

### 19. MultiKernelBench: A Multi-Platform Benchmark for Kernel Generation
- **Authors:** Zhongzhen Wen, Yinghui Zhang, Zhong Li, Zhongxin Liu, Linna Xie, Tian Zhang
- **Year:** 2025
- **Venue / ID:** arXiv:2507.17773
- **URL:** https://arxiv.org/abs/2507.17773
- **Summary:** Evaluates 7 state-of-the-art LLMs across 285 deep-learning kernel tasks in 14 categories targeting three hardware platforms (NVIDIA GPUs, Huawei NPUs, Google TPUs) via a modular backend abstraction. Finds sharp task-category variance and severe generalization collapse on hardware platforms with lower pretraining exposure, partially mitigated by category-aware one-shot exemplars.
- **Relevance to AKOL:** Reinforces how platform/language pretraining exposure confounds cross-target comparisons, paralleling AKOL's comparison of high-exposure CUDA C++ against lower-exposure Julia CUDA.jl.

### 20. FastKernels: Benchmarking GPU Kernel Generation in Production
- **Authors:** Gabriele Oliaro, Jaeseong Lee, Yichao Fu, Zhaoyuan Su, Owen Lu, Sreeram Vennam, May Jiang, Junli Wang, Shinya Takamaeda-Yamazaki, Yuxiong He, Samyam Rajbhandari
- **Year:** 2026
- **Venue / ID:** arXiv:2605.23215
- **URL:** https://arxiv.org/abs/2605.23215
- **Summary:** Benchmarks five coding agents (6,900 agent-hours) on 384 hierarchical tasks covering 94.6% of HuggingFace Transformers architectures, scoring kernels both in isolation and end-to-end against production framework kernels. Isolated speedups of 1.6–6.6× collapse to at most 1.25× end-to-end, only 20% of winning kernel sets run correctly in-situ, and isolated kernel scores invert agent rankings (Claude Code matches or beats KDA per-kernel, yet KDA scores 3× higher end-to-end).
- **Relevance to AKOL:** Warns that naive/weak baselines and isolated metrics can invert relative rankings—directly sharpening AKOL's C2 requirement for calibrated naive baselines and hardware-grounded SOL ceilings.

---

## 4. LLM Translation Between Parallel Programming Models

### 21. CodeRosetta: Pushing the Boundaries of Unsupervised Code Translation for Parallel Programming
- **Authors:** Ali TehraniJamsaz, Arijit Bhattacharjee, Le Chen, Nesreen K. Ahmed, Amir Yazdanbakhsh, Ali Jannesari
- **Year:** 2024
- **Venue / ID:** arXiv:2410.20527
- **URL:** https://arxiv.org/abs/2410.20527
- **Summary:** Trains an unsupervised encoder-decoder transformer with tailored parallel-semantics objectives for bidirectional C++↔CUDA and Fortran↔parallel C++ translation. Outperforms closed-source general LLMs on C++→CUDA by 22.08 BLEU, 14.39 CodeBLEU, and 2.75% compilation accuracy, and improves Fortran→parallel C++ by at least 4.63 CodeBLEU over open and closed code LLMs.
- **Relevance to AKOL:** Shows that off-the-shelf LLMs struggle with parallel semantic boundaries between host languages and accelerator extensions unless explicitly trained on parallel structural mappings.

### 22. LASSI: An LLM-based Automated Self-Correcting Pipeline for Translating Parallel Scientific Codes
- **Authors:** Matthew T. Dearing, Yiheng Tao, Xingfu Wu, Zhiling Lan, Valerie Taylor
- **Year:** 2024
- **Venue / ID:** IEEE CLUSTER Workshops 2024, pp. 136–143 / arXiv:2407.01638
- **URL:** https://arxiv.org/abs/2407.01638
- **Summary:** Builds an automated compiler- and execution-feedback self-correcting translation loop between OpenMP target offload and CUDA across four LLMs. Achieves 80% functional correctness for OpenMP→CUDA and 85% for CUDA→OpenMP, with ~78% of OpenMP→CUDA and ~62% of CUDA→OpenMP translations running within 10% of or faster than original native benchmarks.
- **Relevance to AKOL:** Demonstrates that closed-loop compilation/runtime feedback bridges parallel-model translation asymmetry, while showing directional performance loss when moving from lower-level CUDA to higher-level directive models (OpenMP offload).

### 23. Fortran2CPP: Automating Fortran-to-C++ Translation using LLMs via Multi-Turn Dialogue and Dual-Agent Integration
- **Authors:** Le Chen, Bin Lei, Dunzhi Zhou, Pei-Hung Lin, Chunhua Liao, Caiwen Ding, Ali Jannesari
- **Year:** 2024
- **Venue / ID:** arXiv:2412.19770
- **URL:** https://arxiv.org/abs/2412.19770
- **Summary:** Uses a dual-LLM Questioner-Solver agent loop (translation, compilation, execution, unit testing, error fixing) to synthesize 11.7k multi-turn Fortran-to-C++ dialogues. Fine-tuning open-weight LLMs on this corpus yields up to a 3.31× gain in CodeBLEU and a 92% increase in compilation success rate, overcoming legacy HPC data scarcity.
- **Relevance to AKOL:** Confirms that multi-turn iterative feedback is decisive for low-resource scientific languages (Fortran), analogous to how bash/compiler loops aid open-weight agents in Julia CUDA.jl.

### 24. From Legacy Fortran to Portable Kokkos: An Autonomous Agentic AI Workflow
- **Authors:** Sparsh Gupta, Kamalavasan Kamalakkannan, Maxim Moraru, Galen Shipman, Patrick Diehl
- **Year:** 2025
- **Venue / ID:** arXiv:2509.12443 (LA-UR-25-28882)
- **URL:** https://arxiv.org/abs/2509.12443
- **Summary:** Evaluates a multi-agent workflow that autonomously translates, compiles, tests, debugs, and optimizes legacy Fortran scientific kernels (including a multi-file production climate kernel) into portable Kokkos C++ on an NVIDIA A100. Proprietary models (GPT-5, o4-mini-high) reliably beat Fortran baselines for a few dollars per run, while open-weight models (`gpt-oss-120b`, `Qwen3.5-397B-A17B`) handle simple kernels but fail on advanced Kokkos abstractions like parallel reductions and hierarchical parallelism.
- **Relevance to AKOL:** Directly reveals a model-tier × abstraction-complexity interaction in autonomous GPU porting—open-weight agents break down specifically on higher-level parallel abstractions (hierarchical/reduction APIs), predicting a key C3 finding for AKOL.

### 25. LLM-Based Porting of Optimized C++ to CUDA Through Deoptimization and Reoptimization
- **Authors:** Daichi Mukunoki, Ryo Mikasa, Shunichiro Hayashi, Tetsuya Hoshino, Takahiro Katagiri
- **Year:** 2026
- **Venue / ID:** arXiv:2606.06063
- **URL:** https://arxiv.org/abs/2606.06063
- **Summary:** Tests whether simplifying CPU-optimized C++ before porting and reoptimizing for CUDA ("Deopt-Reopt") outperforms direct translation on 12 HPC kernels across `gpt-oss-120b` and `qwen-3-235b` in single-shot and iterative modes. Deopt-Reopt yields large speedups where CPU and GPU designs diverge sharply (e.g., `conv2d`, `ddgemm`, `bgemm`) but loses on other kernels and has mixed feasibility, proving that the starting code's abstraction/optimization state strongly biases LLM GPU porting.
- **Relevance to AKOL:** Directly illuminates AKOL's C2 challenge: the exact form of the starting naive kernel (how clean vs. idiomatically structured it is) non-trivially governs which optimizations an agent discovers.

---

## 5. DSLs for LLMs & Whether Higher-Level Abstractions Yield Faster Code

### 26. Improving Efficiency of GPU Kernel Optimization Agents using a Domain-Specific Language and Speed-of-Light Guidance
- **Authors:** Siva Kumar Sastry Hari, Vignesh Balaji, Sana Damani, Qijing Huang, Christos Kozyrakis
- **Year:** 2026
- **Venue / ID:** arXiv:2603.29010
- **URL:** https://arxiv.org/abs/2603.29010
- **Summary:** Argues that too-low abstractions waste LLM reasoning on boilerplate while too-high abstractions hide key tuning levers, introducing $\mu$CUTLASS (an in-context-learnable DSL over CUTLASS) paired with Speed-of-Light (SOL) roofline guidance. On 59 KernelBench tasks under equal iteration budgets, switching GPT-5-mini from low-level CUDA to $\mu$CUTLASS flips a 0.40× geomean regression into a 1.27× speedup over PyTorch; adding SOL steering lifts this to 1.56×, cuts tokens by 19–43%, enables weaker models to beat stronger low-level agents, and flags benchmark-gaming kernels.
- **Relevance to AKOL:** The single closest methodological paper to AKOL: directly validates both the abstraction-level hypothesis (C1) and SOL headroom metrics, while leaving open whether general-purpose languages (Triton, Julia CUDA.jl) behave like $\mu$CUTLASS on non-CUTLASS novel kernels (C3).

### 27. Effect of Abstractions and Prompting Strategies on LLM-Guided High-Performance Optimizations
- **Authors:** Jiří Klepl, Matyáš Brabec, Martin Kruliš
- **Year:** 2026
- **Venue / ID:** arXiv:2608.08085
- **URL:** https://arxiv.org/abs/2608.08085
- **Summary:** Directly tests whether established HPC scheduling/layout DSL abstractions—Halide, Exo, and Noarr—improve LLM-guided optimization over generating raw C on PolyBench. Finds the opposite: LLMs given explicit optimization goals achieve higher measured speedups and higher validity rates in raw C than when writing pipelines/schedules in Halide, Exo, or Noarr, and notes no positive correlation between LLM competence and a framework's popularity or age.
- **Relevance to AKOL:** Supplies the crucial empirical counterpoint to Hari et al. (2026), proving that high-level HPC DSLs can *hurt* LLM performance when their abstractions conflict with LLM priors—central to AKOL's C1 and C3 framing.

### 28. Exo-GPU: Safe, Imperative, User-schedulable Programming for Tensor Cores
- **Authors:** David Zhao Akeley, Yuka Ikarashi, Jonathan Ragan-Kelley
- **Year:** 2026
- **Venue / ID:** arXiv:2609.16389
- **URL:** https://arxiv.org/abs/2609.16389
- **Summary:** Diagnoses the core GPU abstraction dilemma: CUDA C++/intrinsics give full control over asynchronous Tensor Core (`wgmma`) and `TMA` concurrency without safety, whereas Triton's tile model hides async instructions inside the compiler backend and limits peak tuning. Proposes Exo-GPU, which treats parallelism and synchronization as compiler-verified annotations on sequential code, achieving >80% of theoretical peak on H100 GEMMs and occasionally beating cuBLAS.
- **Relevance to AKOL:** Precisely formalizes the speed-of-light ceiling gap between low-level CUDA and tile-level Triton—essential for explaining C1 when Triton's compiler cannot express an optimization that CUDA C++ can.

### 29. DRTriton: Large-Scale Synthetic Data Driven Reinforcement Learning for Triton Kernel Generation
- **Authors:** Siqi Guo, Ming Lin, Tianbao Yang
- **Year:** 2026
- **Venue / ID:** NeurIPS 2026 / arXiv:2603.21465
- **URL:** https://arxiv.org/abs/2603.21465
- **Summary:** Targets Triton as a higher-level intermediate language compiled to CUDA at runtime, combining unbiased synthetic PyTorch operator generation (CSP-DAG), curriculum RL with decoupled correctness/speed rewards, and test-time search. A 7B model (DRTriton-7B) beats PyTorch on 92% of KernelBench Level 2 tasks versus 23% for GPT-5.2 and 19% for Claude-Sonnet-4.5.
- **Relevance to AKOL:** Demonstrates both how severely general-purpose frontier LLMs still underperform on Triton out of the box and how far Triton's compact search space amplifies RL/search-based kernel synthesis.

### 30. GPUPhysBench: Benchmarking Coding Agents for Correct and Efficient GPU Physics Simulation
- **Authors:** Yuchen Sun, Jinjin He, Sinan Wang, Bo Zhu
- **Year:** 2026
- **Venue / ID:** arXiv:2609.35639
- **URL:** https://arxiv.org/abs/2609.35639
- **Summary:** Benchmarks six frontier agent harnesses on 50 GPU physical-simulation tasks (fluids, deformable solids, granular media) under fixed time budgets, including reference comparisons against high-level GPU physics DSLs (Taichi and NVIDIA Warp). Although the top two agents pass all 50 tasks functionally, the fastest reaches $\ge 0.9\times$ expert reference speed on only 22% of tasks (and never exceeds $1.05\times$), with the largest deficits in irregular collision detection, constraint solving, and iterative solvers.
- **Relevance to AKOL:** Extends GPU agent benchmarking outside dense ML kernels into irregular scientific workloads where Triton/ML DSLs fit poorly, motivating AKOL's novel-twin tasks and cross-abstraction evaluation.

---

## 6. LLM-Guided Schedule Search & Compiler Optimization (Halide, TVM, Tiramisu, MLIR)

### 31. Agentic Auto-Scheduling: An Experimental Study of LLM-Guided Loop Optimization
- **Authors:** Massinissa Merouani, Islem Kara Bernou, Riyadh Baghdadi
- **Year:** 2025
- **Venue / ID:** PACT 2025 / arXiv:2511.00592
- **URL:** https://arxiv.org/abs/2511.00592
- **Summary:** Introduces ComPilot, a closed-loop agentic framework where off-the-shelf zero-shot LLMs iteratively propose loop-nest schedules to the Tiramisu polyhedral compiler, receiving legality checks and measured speedups back as feedback. Across PolyBench, ComPilot achieves 2.66× (single run) and 3.54× (best-of-5) geometric-mean speedups over unoptimized baselines and competes closely with—or beats—the Pluto polyhedral optimizer.
- **Relevance to AKOL:** Shows that grounding zero-shot LLMs in a schedule compiler's legality and timing feedback turns them into competitive optimizers without fine-tuning, informing how compiler diagnostics help or hinder AKOL's bash agents.

### 32. REASONING COMPILER: LLM-Guided Optimizations for Efficient Model Serving
- **Authors:** Annabelle Sujun Tang, Christopher Priebe, Rohan Mahapatra, Lianhui Qin, Hadi Esmaeilzadeh
- **Year:** 2025
- **Venue / ID:** NeurIPS 2025 / arXiv:2506.01374
- **URL:** https://arxiv.org/abs/2506.01374
- **Summary:** Formulates tensor/serving compiler optimization as a sequential context-aware decision process pairing an untrained reasoning LLM (as a hardware-informed transformation proposer) with Monte Carlo Tree Search (MCTS). Achieves substantial serving speedups with far fewer hardware evaluation samples than stochastic neural autoschedulers (e.g., TVM-style search), showing that LLM structural priors drastically boost sample efficiency.
- **Relevance to AKOL:** Highlights why single-session LLM agents with limited trial budgets can find strong optimizations rapidly when structural priors align with the target representation.

### 33. A Reinforcement Learning Environment for Automatic Code Optimization in the MLIR Compiler
- **Authors:** Mohammed Tirichine, Nassim Ameur, Nazim Bendib, Iheb Nassim Aouadj, Bouchama Djad, Rafik Bouloudene, Riyadh Baghdadi
- **Year:** 2024
- **Venue / ID:** arXiv:2409.11068
- **URL:** https://arxiv.org/abs/2409.11068
- **Summary:** Builds MLIR-RL, an automatic optimization environment over the MLIR Linalg dialect using a factored multi-discrete action space and "level pointers" to shrink loop-interchange search spaces. Validates policy learning on both PyTorch deep-learning graphs and scientific Lattice QCD kernels, demonstrating how compiler-IR action-space design governs search tractability.
- **Relevance to AKOL:** Illustrates the compiler-IR level of abstraction (MLIR Linalg, which underpins Triton's backend), clarifying the boundary between source-level optimization by an LLM agent and IR-level scheduling by a compiler (C1).

### 34. LLM-Vectorizer: LLM-based Verified Loop Vectorizer
- **Authors:** Jubi Taneja, Avery Laird, Cong Yan, Madan Musuvathi, Shuvendu K. Lahiri
- **Year:** 2024
- **Venue / ID:** arXiv:2406.04693
- **URL:** https://arxiv.org/abs/2406.04693
- **Summary:** Employs a finite-state-machine multi-agent LLM loop with test feedback to rewrite scalar array loops into explicit SIMD vectorized code, paired with Alive2 bounded translation validation over LLVM IR. Achieves 1.1×–9.4× runtime speedups over GCC, Clang, and Intel Compiler auto-vectorizers on TSVC loops while formally verifying 38.2% of vectorizations.
- **Relevance to AKOL:** Demonstrates that LLMs can outperform production compilers on targeted low-level vector/parallel transformations when compiler heuristics fail, while underscoring why independent correctness verification is essential.

---

## 7. Which Optimizations LLMs Choose or Fail At (Priors vs. Search, Efficiency & Failure Modes)

### 35. Prior Knowledge or Search? A Study of LLM Agents in Hardware-Aware Code Optimization
- **Authors:** Dmitry Redko, Albert Fazlyev, Konstantin Sozykin, Maria Ivanova, Evgeny Burnaev, Egor Shvetsov
- **Year:** 2026
- **Venue / ID:** arXiv:2605.19782
- **URL:** https://arxiv.org/abs/2605.19782
- **Summary:** Runs three controlled experiments across six GPU representations (CUDA, OpenCL, HIP, TVM IR, SYCL, Triton) to dissect whether optimization agents truly search or just replay pretrained priors. Finds that: (1) LLMs behave as greedy local optimizers; (2) zero-shot kernels ignore explicit input sizes, collapsing to canonical pretrained tile parameters and degrading sharply on uncommon problem sizes in every language; and (3) under closed-loop feedback, CUDA improves monotonically while low-density TVM IR actively degrades.
- **Relevance to AKOL:** Directly predicts and explains AKOL's core hypotheses: why novel twin tasks break memorized priors, and why feedback loops succeed in high-density CUDA but stall or regress in low-density/low-resource representations (C3).

### 36. EffiBench-X: A Multi-Language Benchmark for Measuring Efficiency of LLM-Generated Code
- **Authors:** Yuhao Qing, Boyu Zhu, Mingzhe Du, Zhijiang Guo, Terry Yue Zhuo, Qianru Zhang, Jie M. Zhang, Heming Cui, Siau-Cheng Khoo, Luu Anh Tuan, David Lo, Shuai Wang
- **Year:** 2025
- **Venue / ID:** NeurIPS 2025 (Datasets and Benchmarks Track) / arXiv:2505.13004
- **URL:** https://arxiv.org/abs/2505.13004
- **Summary:** Benchmarks execution efficiency of frontier LLMs against human-expert solutions across six languages (Python, C++, Java, JavaScript, Ruby, Go). Even the strongest model (Qwen3-32B) reaches only ~62% of human efficiency on average, and LLMs systematically score closer to human experts in high-level scripting languages (Python, Ruby, JS) than in lower-level compiled languages (C++, Java, Go).
- **Relevance to AKOL:** Exposes the exact C1/C2 measurement hazard: relative-to-baseline or relative-to-human ratios naturally flatter higher-level languages where the runtime/compiler shrinks the performance spread between naive and expert code.

### 37. Learning Performance-Improving Code Edits (PIE)
- **Authors:** Alexander Shypula, Aman Madaan, Yimeng Zeng, Uri Alon, Jacob Gardner, Milad Hashemi, Graham Neubig, Parthasarathy Ranganathan, Osbert Bastani, Amir Yazdanbakhsh
- **Year:** 2024
- **Venue / ID:** ICLR 2024 (Spotlight) / arXiv:2302.07867
- **URL:** https://arxiv.org/abs/2302.07867
- **Summary:** Curates >77k slow–fast C++ submission pairs evaluated deterministically in the gem5 simulator to study high-level algorithmic and API performance optimizations that compilers miss. Combining retrieval-based prompting, performance-conditioned fine-tuning, and self-play reaches 6.86× mean speedup (exceeding average human programmers at 3.66×), while revealing that unadapted LLMs overwhelmingly default to local syntactic tweaks rather than structural algorithmic rewrites.
- **Relevance to AKOL:** Establishes the taxonomy separating syntactic/micro-level edits from algorithmic/structural edits and highlights the necessity of low-noise timing harnesses.

### 38. KernelBenchX: A Comprehensive Benchmark for Evaluating LLM-Generated GPU Kernels
- **Authors:** Han Wang, Jintao Zhang, Kai Jiang, Haoxu Wang, Jianfei Chen, Jun Zhu
- **Year:** 2026
- **Venue / ID:** arXiv:2605.04956
- **URL:** https://arxiv.org/abs/2605.04956
- **Summary:** Evaluates five Triton generation methods across 176 tasks in 15 categories to diagnose where and why LLM Triton optimization breaks down. Finds that: (1) task category explains ~3× more variance in semantic correctness than method design (72% of Fusion tasks fail across all methods; quantization is 0/30); (2) iterative refinement rescues compilation (52.3%→68.8%) while average speedup *drops* (1.58×→1.44×); and (3) 46.6% of functionally correct Triton kernels run slower than PyTorch eager, with up to 21.4× cross-hardware speedup variance.
- **Relevance to AKOL:** Catalogues concrete Triton failure modes (global coordination, fusion, numerical contracts, and correctness-rescue speed regressions) that directly guide AKOL's failure-mode analysis (C3).

### 39. CUDA-L1: Improving CUDA Optimization via Contrastive Reinforcement Learning
- **Authors:** Xiaoya Li, Albert Wang, Guoyin Wang, Jiwei Li, Chris Shum
- **Year:** 2026
- **Venue / ID:** ICLR 2026 / arXiv:2507.14111
- **URL:** https://arxiv.org/abs/2507.14111
- **Summary:** Applies contrastive RL with speedup rewards over KernelBench's 250 CUDA kernels on A100, achieving 3.12× mean (1.42× median) speedup over default baselines and 2.77× over `torch.compile`. Qualitative trajectory analysis reveals that out-of-the-box LLMs fail to combine synergistic GPU optimizations or reject harmful "textbook" optimizations, whereas RL learns multiplicative optimization combinations and bottleneck-specific pruning.
- **Relevance to AKOL:** Explains why single-session unadapted agents often apply individually reasonable CUDA tricks (tiling, unrolling) that interact negatively or target the wrong bottleneck.

### 40. Optimizing CUDA like a Human: Micro-Profiling Tools as Expert Surrogates for LLM-Based GPU Kernel Optimization (KernelPro)
- **Authors:** Jiading Gai, Shuai Zhang, Kaj Bostrom, Jin Huang, Vihang Patil, Haoyang Fang, Bernie Wang, Huzefa Rangwala, George Karypis
- **Year:** 2026
- **Venue / ID:** arXiv:2606.26453
- **URL:** https://arxiv.org/abs/2606.26453
- **Summary:** Combines roofline-based bottleneck classification, semantic micro-profiling tools (`ncu`, SASS, `nsys`) translated into natural-language diagnoses, MCTS, and autonomous CuTe/CUTLASS code search. Achieves 2.42×/4.69×/5.30× geomean speedups on KernelBench L1/L2/L3 and 1.23× over hand-tuned Triton on VeOmni MoE kernels via raw CUDA+CuTe Hopper WGMMA; ablations prove semantic micro-profiling beats raw profiler counters ($p<0.0001$) and MCTS beats greedy search by 26% ($p=0.004$).
- **Relevance to AKOL:** Shows both that LLMs misdiagnose raw hardware counters without semantic interpretation and that raw CUDA+CuTe can surpass hand-tuned Triton when an agent exploits Hopper-level abstractions Triton hides.

---

## Top 8 Most Relevant

1. **Hari et al. (2026), `arXiv:2603.29010`** — *Improving Efficiency of GPU Kernel Optimization Agents using a Domain-Specific Language and Speed-of-Light Guidance*: Closest direct precedent to AKOL's core thesis; empirically proves that raising abstraction level ($\mu$CUTLASS vs. raw CUDA) flips regressions into speedups and introduces Speed-of-Light (SOL) headroom both to steer agents and to catch benchmark gaming.
2. **Redko et al. (2026), `arXiv:2605.19782`** — *Prior Knowledge or Search? A Study of LLM Agents in Hardware-Aware Code Optimization*: Tests six GPU representations (CUDA, Triton, TVM IR, SYCL, HIP, OpenCL), showing that LLMs ignore problem sizes via pretrained priors, fail sharply on uncommon sizes across all languages, and improve monotonically under feedback in CUDA while actively degrading in low-density TVM IR—directly underpinning AKOL's twin-task and low-resource language hypotheses (C3).
3. **Klepl, Brabec, Kruliš (2026), `arXiv:2608.08085`** — *Effect of Abstractions and Prompting Strategies on LLM-Guided High-Performance Optimizations*: Supplies the sharp empirical antithesis to Hari et al., finding that LLMs achieve higher performance and validity generating raw C than using Halide, Exo, or Noarr abstractions—directly framing AKOL's C1/C3 debate over when abstraction helps vs. hurts.
4. **Nichols et al. (2024), HPDC '24 / `arXiv:2401.12554`** — *Can Large Language Models Write Parallel Code? (ParEval)*: The canonical cross-parallel-model benchmark (OpenMP, MPI, Kokkos, CUDA, HIP) with speedup and parallel-efficiency metrics; AKOL generalizes this design from one-shot parallel generation to live agentic GPU optimization across abstraction tiers.
5. **Zhang et al. (2026), `arXiv:2607.16241`** — *KernelBench-Verified: Do LLM-Generated Kernels Actually Beat PyTorch?*: Exposes severe baseline inflation and reward hacking in GPU kernel benchmarks (dropping GPT-5.5 from 1.43× to 0.88×), providing direct empirical justification for AKOL's hidden judge API, hardened baselines (C2), and SOL metrics.
6. **Qing et al. (2025), NeurIPS 2025 / `arXiv:2505.13004`** — *EffiBench-X: A Multi-Language Benchmark for Measuring Efficiency of LLM-Generated Code*: Shows that LLMs look systematically more efficient (relative to humans) in high-level languages than in compiled low-level languages, directly crystallizing AKOL's C1/C2 fairness problem when comparing Triton against CUDA C++.
7. **Bantel et al. (2026), `arXiv:2606.16534`** — *Generated, Parallel, Scalable? A Study of Agentic AI-Generated Julia Code on Supercomputers*: The only 2026 agentic study of parallel Julia HPC code across frontier proprietary and open-weight models, revealing that higher-level Julia parallel abstractions (`Dagger.jl`) induce severe scaling bugs relative to lower-level models (`Base.Threads`, `MPI.jl`).
8. **Wang et al. (2026), `arXiv:2605.04956`** — *KernelBenchX: A Comprehensive Benchmark for Evaluating LLM-Generated GPU Kernels*: Systematically isolates why Triton LLM optimization fails (task structure explains 3× more variance than method; iterative rescue lowers average speedup; 46.6% of correct kernels are slower than PyTorch eager), giving AKOL concrete diagnostic axes for C3.

---

## Gaps: What Nobody Seems to Have Done

1. **No controlled, same-task, live-agent GPU optimization benchmark spanning distinct abstraction tiers (CUDA C++ vs. Julia `CUDA.jl` vs. Triton) with unified Speed-of-Light scoring.** Existing benchmarks either lock into one target language (KernelBench/CUDA-L1 on CUDA, TritonBench/KernelBenchX on Triton), test CPU/host languages (EffiBench-X, Klepl et al. on PolyBench), compare one-shot parallel *generation* rather than iterative *optimization* (ParEval, Godoy et al., Redko et al.'s zero-shot sweep), or test a single custom DSL ($\mu$CUTLASS) restricted to CUTLASS-shaped GEMM/epilogue problems.
2. **No principled methodology for separating "compiler-gifted baseline performance" from "agent-contributed optimization skill" across abstraction levels (AKOL's C1 & C2).** High-level compilers (Triton's automatic coalescing/shared-memory staging/pipelining; Julia's `@cuda` + broadcast/array fusion) already perform optimizations that a naive CUDA C++ kernel omits, so raw speedup over a naive implementation inflates CUDA C++ while raw absolute runtime or fraction-of-SOL can flatter Triton's compiler—nobody has decomposed total %SOL into *naive-baseline %SOL*, *compiler-floor %SOL*, and *agent-added %SOL delta* on identical mathematical specs.
3. **No paired "textbook vs. authored novel twin" design in GPU kernel optimization to separate memorization from real hardware reasoning.** Redko et al. (2026) perturb tensor *sizes* and find sharp collapse, and KernelBench-Verified hardens *test inputs*, but no benchmark pairs each canonical textbook kernel (e.g., GEMM, reduction, softmax, stencil) with a structurally matched, freshly authored novel twin that shares roofline characteristics (arithmetic intensity, memory pattern, SOL bound) yet has zero GitHub/pretraining footprint—which is the cleanest way to test whether higher-level abstractions help *more* on novel kernels where CUDA memorization breaks down (C3).
4. **Almost zero empirical evaluation of LLM coding agents on Julia GPU programming (`CUDA.jl` / `KernelAbstractions.jl`) under real GPU profiling and optimization.** Godoy et al. (2023) tested one-shot Codex without execution speed; Bantel et al. (2026) tested agentic Julia on CPU/distributed supercomputers (`Base.Threads`, `MPI.jl`, `Dagger.jl`), not GPUs. Whether a low-resource, high-productivity GPU language (`CUDA.jl`) lets frontier agents leverage Julia's expressiveness or collapses due to scarce `CUDA.jl` optimization priors and LLVM/PTX type-stability traps remains completely unmeasured.
5. **No quantitative test of training-data share vs. abstraction level as competing predictors of *optimization* (not just pass@1 correctness) across open-weight and proprietary models.** StarCoder (2023) established log-linear $R^2 \approx 0.51$ for pass@1 correctness, and Redko et al. (2026) compared high-density CUDA against low-density TVM IR, but nobody has mapped the 2×2 interaction of *{high vs. low pretraining share}* × *{low vs. high abstraction level}* (CUDA C++ = high share/low abstraction; Triton = medium-high share/high abstraction; Julia `CUDA.jl` = low share/medium-high abstraction) across proprietary and open-weight coding agents in a single controlled study.
6. **Limited study of which *specific* GPU optimization mechanisms agents attempt, succeed at, or omit across languages under a fixed live-session budget.** Prior failure studies examine either CPU algorithmic edits (PIE, EffiBench), single-language Triton bugs (KernelBenchX), or RL-trained specialists (CUDA-L1, KernelPro); there is no cross-language optimization-move audit comparing whether the *same* agent with bash + profiler tools discovers shared-memory tiling, bank-conflict padding, vectorized loads, warp shuffles, register blocking, or loop fusion in CUDA C++ vs. Julia `CUDA.jl` vs. Triton—and where each language's abstraction boundary silently blocks or automates those moves.
