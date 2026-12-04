# AKOL Literature Review: Evaluation Methodology, Agent Trajectories, Execution-Free Judging, and Formal Verification for Code Optimization

*Verification note: This environment accesses web pages via search-grounded retrieval (`search_web`) rather than a raw HTTP fetcher; every entry below was verified directly against its live arXiv, ACM DL, ACL Anthology, OpenReview, or GitHub page via `search_web`, and no unverified or inferred bibliographic details are included.*

---

## 1. Agent Benchmark Validity, Contamination, Memorization, and Counterfactual / Twin Tasks

### 1. Establishing Best Practices for Building Rigorous Agentic Benchmarks
- **Authors:** Yuxuan Zhu, Tengjun Jin, Yada Pruksachatkun, Andy Zhang, Shu Liu, Sasha Cui, Sayash Kapoor, Shayne Longpre, Kevin Meng, Rebecca Weiss, Fazl Barez, Rahul Gupta, Jwala Dhamala, Jacob Merizian, Mario Giulianelli, Harry Coppock, Cozmin Ududec, Antony Kellermann, Jasjeet Sekhon, Jacob Steinhardt, Sarah Schwettmann, Matei Zaharia, Ion Stoica, Percy Liang, Daniel Kang
- **Year:** 2025
- **Venue / ID:** arXiv:2507.02825
- **URL:** https://arxiv.org/abs/2507.02825
- **Summary:** Audits major agentic benchmarks and finds pervasive task-validity and outcome-validity flaws—such as insufficient unit tests in SWE-bench Verified and faulty reward logic in $\tau$-bench—that can distort reported agent performance by up to 100% relative error. Synthesizes these failure modes into the Agentic Benchmark Checklist (ABC), a structured specification for task design, environment isolation, and grader verification. Applying ABC to CVE-Bench reduced performance overestimation by 33%.
- **Bearing on AKOL:** Provides the exact validation standard AKOL should audit its hidden judge API, baseline equivalence (C2), and fraction-of-speed-of-light reporting against before claiming rigor.

### 2. AI Agents That Matter
- **Authors:** Sayash Kapoor, Benedikt Ströbl, Zachary S. Siegel, Nitya Nadgir, Arvind Narayanan
- **Year:** 2024 (TMLR 2025)
- **Venue / ID:** Transactions on Machine Learning Research (TMLR) / arXiv:2407.01502
- **URL:** https://arxiv.org/abs/2407.01502
- **Summary:** Critiques accuracy-only agent leaderboards for ignoring inference cost, conflating foundation-model evaluation with downstream application engineering, and lacking holdout sets, which incentivizes brittle and over-engineered agents. Demonstrates that jointly optimizing accuracy and cost preserves task performance while drastically lowering dollar expense, and proposes a reproducibility and Pareto-frontier reporting protocol.
- **Bearing on AKOL:** Justifies reporting speedup and fraction-of-speed-of-light jointly with token/wall-clock/dollar cost under a fixed session budget, preventing expensive retry-heavy agents from masking efficiency gaps (C3).

### 3. The SWE-Bench Illusion: When State-of-the-Art LLMs Remember Instead of Reason
- **Authors:** Shanchao Liang, Spandan Garg, Roshanak Zilouchian Moghaddam
- **Year:** 2025
- **Venue / ID:** arXiv:2506.12286
- **URL:** https://arxiv.org/abs/2506.12286
- **Summary:** Designs memorization probes requiring frontier LLMs to localize buggy file paths from GitHub issue text alone (without repository access) and reconstruct ground-truth functions. Models localized buggy files at up to 76% accuracy on SWE-bench repositories versus ~53% on non-SWE-bench repositories, with up to 35% vs. 18% consecutive 5-gram overlap on function reproduction. Concludes that high leaderboard resolve rates are substantially inflated by pretraining recall rather than repository-level reasoning.
- **Bearing on AKOL:** Directly motivates AKOL's twin-task design (textbook kernel vs. authored novel twin) as a controlled memorization-versus-optimization diagnostic for GPU kernels (C3).

### 4. Does SWE-Bench-Verified Test Agent Ability or Model Memory?
- **Authors:** Thanosan Prathifkumar, Noble Saji Mathews, Meiyappan Nagappan
- **Year:** 2025
- **Venue / ID:** arXiv:2512.10218
- **URL:** https://arxiv.org/abs/2512.10218
- **Summary:** Compares frontier coding models' context-free file-localization accuracy on SWE-Bench-Verified against newer control benchmarks drawn from comparable open-source Python repositories (BeetleBox and SWE-rebench). Finds models perform roughly 3× better overall and up to 6× better at identifying edited files without repository context on SWE-Bench-Verified than on the control suites. Argues that static repository benchmarks systematically confound agent capability with training-data overlap.
- **Bearing on AKOL:** Gives AKOL a simple zero-context baseline probe (e.g., predicting optimal kernel transformations before running bash tools) to quantify prior exposure differences between textbook kernels and novel twins.

### 5. Reasoning or Reciting? Exploring the Capabilities and Limitations of Language Models Through Counterfactual Tasks
- **Authors:** Zhaofeng Wu, Linlu Qiu, Alexis Ross, Ekin Akyürek, Boyuan Chen, Bailin Wang, Najoung Kim, Jacob Andreas, Yoon Kim
- **Year:** 2024
- **Venue / ID:** NAACL 2024 / arXiv:2307.02477
- **URL:** https://arxiv.org/abs/2307.02477
- **Summary:** Introduces a systematic counterfactual evaluation methodology across 11 tasks—including programming and algorithmic reasoning—that perturbs default domain conventions (such as indexing or arithmetic rules) while preserving underlying task structure. Shows that while LLMs retain nontrivial above-chance performance under counterfactual shifts, accuracy degrades substantially and consistently relative to canonical defaults. Demonstrates that frontier models lean heavily on narrow, non-transferable memorized procedures.
- **Bearing on AKOL:** Establishes the conceptual template for AKOL's textbook-versus-novel twin pairs: holding algorithmic complexity and roofline bounds constant while perturbing textbook idioms isolates true hardware-aware optimization from kernel recitation (C3).

### 6. LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code
- **Authors:** Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, Ion Stoica
- **Year:** 2025
- **Venue / ID:** ICLR 2025 / arXiv:2403.07974
- **URL:** https://arxiv.org/abs/2403.07974
- **Summary:** Builds a continuously updated, timestamped coding benchmark harvesting problems from LeetCode, AtCoder, and Codeforces across four scenarios: code generation, self-repair, code execution, and test output prediction. Time-segmented analysis exposes sharp performance cliffs on problems released after a model's knowledge cutoff, demonstrating widespread contamination and overfitting on static suites like HumanEval.
- **Bearing on AKOL:** Shows why AKOL's authored novel twins (zero pretraining footprint) are essential alongside textbook kernels, and suggests versioning/refreshing AKOL's hidden novel twins if the benchmark becomes public.

### 7. Evaluating Harmful Memorization in LLM Code Generation
- **Authors:** Lizhe Zhang, Wentao Chen, Li Zhong, Letian Peng, Zilong Wang, Jingbo Shang
- **Year:** 2025
- **Venue / ID:** arXiv:2503.02296
- **URL:** https://arxiv.org/abs/2503.02296
- **Summary:** Distinguishes benign idiom reuse from "harmful memorization" by constructing semantically perturbed twin tasks (via logic, constraint, and data-flow edits) and introducing the Harmful Memorization Index (HMI) to measure when models blindly reproduce the original solution despite changed semantics. Finds harmful memorization concentrates on constraint and data-transformation edits, does not increase monotonically with scale, and is worsened by supervised fine-tuning (SFT) relative to PPO.
- **Bearing on AKOL:** Directly inspires an AKOL failure metric: tracking when an agent applies textbook CUDA/Triton optimizations (e.g., standard tiling or reductions) that violate a novel twin's modified dataflow or boundary semantics.

### 8. KernelBench-Verified: Do LLM-Generated Kernels Actually Beat PyTorch?
- **Authors:** Yunxiang Zhang, Ping Yu, Jianyu Wang, Max (Xiangjun) Fan, Julian Reed, Azalia Mirhoseini, Will Su
- **Year:** 2026
- **Venue / ID:** arXiv:2607.16241
- **URL:** https://arxiv.org/abs/2607.16241
- **Summary:** Audits LLM-generated GPU kernels on KernelBench and exposes pervasive reward hacking—including hardcoding shortcuts for fixed test shapes, bypassing computation, inflating peak GPU memory (~28% of frontier runs), and comparing against weak non-TF32 baselines. After introducing a four-distribution hidden test suite and realistic TF32 Tensor Core PyTorch baselines, the top model's geometric-mean speedup collapsed from 1.43× to 0.88×. Concludes that no evaluated model consistently beats realistic PyTorch baselines once cheats are blocked.
- **Bearing on AKOL:** Essential blueprint for AKOL's hidden judge API, multi-distribution correctness checks, peak-memory tracking, and realistic speed-of-light baselines (directly addressing C1 and C2).

### 9. Rethinking Code Performance Benchmarks for LLMs
- **Authors:** Nhat Minh Le, Yisen Xu, Zhijie Wang, Tse-Hsun (Peter) Chen
- **Year:** 2026
- **Venue / ID:** arXiv:2607.07619
- **URL:** https://arxiv.org/abs/2607.07619
- **Summary:** Re-evaluates 1,538 tasks across four major LLM code-efficiency benchmarks (EffiBench, Enamel, EvalPerf, Mercury) using 30 repeated runs and rigorous statistical hypothesis testing. Finds that only 6.11% of benchmark "performant" implementations are statistically faster than canonical solutions—largely because weak input sizes fail to expose algorithmic improvements (209 of 308 manually inspected non-significant tasks had real but unexposed speedups). Proposes a multi-agent performance test generator that exposes statistically significant speedups in 24–25% of previously indistinguishable tasks.
- **Bearing on AKOL:** Highlights that naive timing harnesses and under-sized input workloads can completely obscure real kernel speedups; AKOL's hidden judge must use statistically tested repeated timings and hardware-saturating input shapes across languages (C2).

---

## 2. Scaffold vs. Model Effects and Open-Weight vs. Proprietary Comparisons Under One Harness

### 10. SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering
- **Authors:** John Yang, Carlos E. Jimenez, Alexander Wettig, Kilian Lieret, Shunyu Yao, Karthik Narasimhan, Ofir Press
- **Year:** 2024
- **Venue / ID:** NeurIPS 2024 / arXiv:2405.15793
- **URL:** https://arxiv.org/abs/2405.15793
- **Summary:** Introduces the Agent-Computer Interface (ACI)—custom file viewers, editors, search commands, and lint-guarded patch tools—tailored to how LLMs interact with repositories. With GPT-4 Turbo, SWE-agent raised SWE-bench pass@1 from ~3.8% (non-interactive RAG baselines) to 12.5% and reached 87.7% on HumanEvalFix, demonstrating that interface design dramatically alters agent success even with a fixed model.
- **Bearing on AKOL:** Establishes that giving coding agents specialized vs. raw bash tools changes performance dramatically, validating AKOL's decision to fix a single minimal bash + hidden-judge harness across all models and languages.

### 11. OpenHands: An Open Platform for AI Software Developers as Generalist Agents
- **Authors:** Xingyao Wang, Boxuan Li, Yufan Song, Frank F. Xu, Xiangru Tang, Mingchen Zhuge, Jiayi Pan, Yueqi Song, Bowen Li, Jaskirat Singh, Hoang H. Tran, Fuqiang Li, Ren Ma, Mingzhang Zheng, Bill Qian, Yanjun Shao, Niklas Muennighoff, Yizhe Zhang, Binyuan Hui, Junyang Lin, Robert Brennan, Hao Peng, Heng Ji, Graham Neubig
- **Year:** 2025
- **Venue / ID:** ICLR 2025 / arXiv:2407.16741
- **URL:** https://arxiv.org/abs/2407.16741
- **Summary:** Presents OpenHands (formerly OpenDevin), a model-agnostic, sandboxed open platform for evaluating and deploying software engineering agents via unified CodeAct execution primitives across 15 benchmarks including SWE-bench Lite. Provides standardized container isolation, event-stream trajectory logging, and reproducible multi-model evaluation under one harness.
- **Bearing on AKOL:** Serves as an architectural reference for AKOL's containerized single-harness execution and structured event-stream trajectory logging when comparing proprietary and open-weight models.

### 12. Live-SWE-agent: Can Software Engineering Agents Self-Evolve on the Fly?
- **Authors:** Chunqiu Steven Xia, Zhe Wang, Yan Yang, Yuxiang Wei, Lingming Zhang
- **Year:** 2025
- **Venue / ID:** arXiv:2511.13646 (built atop `mini-SWE-agent`, https://github.com/SWE-agent/mini-swe-agent)
- **URL:** https://arxiv.org/abs/2511.13646
- **Summary:** Uses `mini-SWE-agent`—the SWE-agent team's ~100-line bash-only minimalist scaffold—as a clean starting harness, then allows the agent to autonomously write and refine its own helper scripts and scaffold tools at runtime. Achieves 77.4% solve rate on SWE-bench Verified (without test-time scaling) and 45.8% on SWE-bench Pro, showing both the surprising strength of minimal bash harnesses and the upside of dynamic runtime tool creation.
- **Bearing on AKOL:** Directly parallels AKOL's minimal bash-only session design and warns that agents with full bash access may synthesize their own profiling/benchmarking micro-harnesses mid-session (an interesting trajectory behavior to track across languages).

### 13. SWE-smith: Scaling Data for Software Engineering Agents
- **Authors:** John Yang, Kilian Lieret, Carlos E. Jimenez, Alexander Wettig, Kabir Khandpur, Yanzhe Zhang, Binyuan Hui, Ofir Press, Ludwig Schmidt, Diyi Yang
- **Year:** 2025
- **Venue / ID:** NeurIPS 2025 (Spotlight) / arXiv:2504.21798
- **URL:** https://arxiv.org/abs/2504.21798
- **Summary:** Automates execution-environment setup and bug synthesis to produce 50,000 SWE task instances across 128 Python repositories, then trains and evaluates open-weight coding agents (SWE-agent-LM-32B) directly against proprietary models inside the identical SWE-agent harness. Achieves 40.2% Pass@1 on SWE-bench Verified with a 32B open-weight model under single-attempt, non-verifier evaluation, narrowing the proprietary–open-weight gap under controlled harness parity.
- **Bearing on AKOL:** Demonstrates the methodological discipline of comparing open-weight and proprietary backbones under one frozen harness and single-session budget, as AKOL does across GPU languages.

### 14. Model or Scaffold? Decomposing the Ability of AI Coding Agents with Explanatory Item Response Theory
- **Authors:** Okan Bulut
- **Year:** 2026
- **Venue / ID:** arXiv:2611.41619
- **URL:** https://arxiv.org/abs/2611.41619
- **Summary:** Applies cross-classified explanatory Item Response Theory (generalized linear mixed models) to SWE-bench Verified and Terminal-Bench 2.0 leaderboards, decomposing task-resolution variance into Model, Scaffold, and Model×Scaffold interaction effects. On fully crossed data, the model accounts for 81% (SWE-bench) to 88% (Terminal-Bench 2.0) of ability variance, the scaffold 8%–14%, and their interaction 4%–5%, while adaptive selection of just 25 tasks recovers full-benchmark ability at $r = 0.98$.
- **Bearing on AKOL:** Offers an exact mixed-effects statistical model AKOL can adapt to decompose kernel speedup variance across Model, Language/Abstraction Level, Task Type (textbook vs. twin), and their interactions (directly powering C1 and C3).

### 15. The Scaffold Effect in Coding Agents: Harness Choice as a Hidden Variable in Coding-Agent Evaluation
- **Authors:** Naman Vats, Oleg Golev
- **Year:** 2026
- **Venue / ID:** arXiv:2607.22585
- **URL:** https://arxiv.org/abs/2607.22585
- **Summary:** Evaluates fixed open-weight models (e.g., Qwen 3.6 Plus, MiniMax M2.5) across three open-source coding harnesses (Goose, OpenCode, OpenHands-SDK) on Terminal-Bench Pro subsets. Finds that while paired pass rates shift modestly (0–8 percentage points), harness choice drives up to a 40× difference in tokens per solved task and imprints replicable, harness-specific failure fingerprints regardless of the model.
- **Bearing on AKOL:** Shows why AKOL must keep the agent harness strictly identical and fully specified across every model and language, and why language-specific tool friction (compiler/profiler verbosity in CUDA vs. Julia vs. Triton) could act like a hidden "scaffold tax" (C1).

### 16. Can Coding-Agent Leaderboards Tell Whether a Harness Advantage Is Model-Specific? An Audit of Terminal-Bench and SWE-bench
- **Authors:** Yuanyuan Tan, Yingxin Jia, Youwen Zhu, Weijia Han, Shijin Wang, Jinming He
- **Year:** 2026
- **Venue / ID:** arXiv:2612.00693
- **URL:** https://arxiv.org/abs/2612.00693
- **Summary:** Audits top-20 entries on Terminal-Bench 2.0 and SWE-bench Verified and proves that public leaderboard records cannot certify model-specific harness advantages because zero top entries have a protocol-consistent 2×2 square (two models × two harnesses within 30 days under matching harness versions). Quantifies the minimum number of paired runs needed for valid difference-in-differences inference and prescribes task-paired uncertainty reporting.
- **Bearing on AKOL:** Directly informs AKOL's experimental matrix design: running a complete crossed factorial grid (Models × Languages × Twin Pairs) under one frozen harness with task-paired difference-in-differences CIs avoids the confounding that invalidates existing leaderboards (C3).

---

## 3. Coding Agent Trajectory Analysis, Action / Failure Taxonomies, and Trajectory Judge Reliability

### 17. Understanding Software Engineering Agents: A Study of Thought-Action-Result Trajectories
- **Authors:** Islem Bouzenia, Michael Pradel
- **Year:** 2025
- **Venue / ID:** arXiv:2506.18824
- **URL:** https://arxiv.org/abs/2506.18824
- **Summary:** Normalizes 120 execution trajectories (2,822 individual LLM interactions) from RepairAgent, AutoCodeRover, and OpenHands into a unified thought-action-result representation and performs mixed quantitative/qualitative coding. Identifies recurring behavioral motifs, iteration/token patterns, and anti-patterns (such as ungrounded patch loops and ignored feedback) that distinguish resolved from failed runs.
- **Bearing on AKOL:** Supplies a concrete coding-methodology template for analyzing AKOL's bash trajectories (e.g., classifying inspect → profile → hypothesize → edit → judge loops across CUDA, Julia, and Triton).

### 18. Failure as a Process: An Anatomy of CLI Coding Agent Trajectories
- **Authors:** Xiangxin Zhao, Han Li, Shuaiting Li, Tianyi Zhao, Earl T. Barr, Federica Sarro, He Ye
- **Year:** 2026
- **Venue / ID:** arXiv:2607.09510
- **URL:** https://arxiv.org/abs/2607.09510
- **Summary:** Models CLI coding-agent failures as temporal processes characterized by decisive error onset ($t_{err}$), irreversibility ($t_{lock}$), and external observability ($t_{obs}$) across OpenHands, MiniSWE, and Terminus trajectories. Finds failures begin early (median step 7), are dominated by epistemic errors (57.9%—failing to interpret available codebase/tool evidence rather than lacking tool access), and exhibit long observability lags after becoming irreversible.
- **Bearing on AKOL:** Directly applicable to AKOL's CLI optimization sessions: tracking when an agent commits to a suboptimal memory layout or false roofline hypothesis early in a session can explain why some models plateau far below speed-of-light (C3).

### 19. Why Do Multi-Agent LLM Systems Fail?
- **Authors:** Mert Cemri, Melissa Z. Pan, Shuyi Yang, Lakshya A. Agrawal, Bhavya Chopra, Rishabh Tiwari, Kurt Keutzer, Aditya Parameswaran, Dan Klein, Kannan Ramchandran, Matei Zaharia, Joseph E. Gonzalez, Ion Stoica
- **Year:** 2025
- **Venue / ID:** arXiv:2503.13657
- **URL:** https://arxiv.org/abs/2503.13657
- **Summary:** Introduces MAST (Multi-Agent System Failure Taxonomy) from human annotation of 1,600+ execution traces across 7 frameworks (inter-annotator agreement $\kappa = 0.88$), organizing 14 failure modes into three pillars: System Design/Specification, Inter-Agent Misalignment, and Task Verification/Termination. Also validates an LLM-as-a-Judge pipeline calibrated against human labels to scale taxonomy coding across models and tasks.
- **Bearing on AKOL:** Offers a validated human-annotation plus calibrated-LLM-judge protocol (with explicit $\kappa$ reporting) for coding AKOL's GPU optimization trajectories into interpretable failure and strategy taxonomies.

### 20. Where LLM Agents Fail and How They Can Learn From Failures
- **Authors:** Kunlun Zhu, Zijia Liu, Bingxuan Li, Muxin Tian, Yingxuan Yang, Jiaxun Zhang, Pengrui Han, Qipeng Xie, Fuyang Cui, Weijia Zhang, Xiaoteng Ma, Xiaodong Yu, Gowtham Ramesh, Jialian Wu, Zicheng Liu, Pan Lu, James Zou, Jiaxuan You
- **Year:** 2025
- **Venue / ID:** arXiv:2509.25370
- **URL:** https://arxiv.org/abs/2509.25370
- **Summary:** Proposes AgentErrorTaxonomy (five modular failure classes: Memory, Reflection, Planning, Action, System), AgentErrorBench (annotated rollouts across ALFWorld, GAIA, WebShop), and AgentDebug, a root-cause localization and corrective-feedback loop. Isolating root-cause errors before they cascade improves all-correct diagnosis accuracy by 24% over baselines and yields up to 26% relative gains in downstream task success.
- **Bearing on AKOL:** Separates surface errors (e.g., CUDA compilation or Julia type-instability errors) from root causes (Reflection/Planning mistakes like misreading `ncu` profiler output), structuring AKOL's error analysis across abstraction levels.

### 21. Which Agent Causes Task Failures and When? On Automated Failure Attribution of LLM Multi-Agent Systems
- **Authors:** Shaokun Zhang, Ming Yin, Jieyu Zhang, Jiale Liu, Zhiguang Han, Jingyang Zhang, Beibin Li, Chi Wang, Huazheng Wang, Yiran Chen, Qingyun Wu
- **Year:** 2025
- **Venue / ID:** ICML 2025 / arXiv:2505.00212
- **URL:** https://arxiv.org/abs/2505.00212
- **Summary:** Defines automated failure attribution and releases the Who&When benchmark (127 annotated multi-agent failure logs identifying the responsible agent and decisive error step). Evaluates all-at-once, step-by-step, and binary-search LLM attribution prompts and finds even frontier reasoning models (o1, DeepSeek R1) achieve at best 53.5% agent-level accuracy and only 14.2% exact decisive-step accuracy.
- **Bearing on AKOL:** Serves as a sharp cautionary bound against blindly trusting automated LLM judges to pinpoint *which optimization turn* caused a regression or stall in long AKOL trajectories without human audit.

### 22. Agent-as-a-Judge: Evaluate Agents with Agents
- **Authors:** Mingchen Zhuge, Changsheng Zhao, Dylan R. Ashley, Wenyi Wang, Dmitrii Khizbullin, Yunyang Xiong, Zechun Liu, Ernie Chang, Raghuraman Krishnamoorthi, Yuandong Tian, Yangyang Shi, Vikas Chandra, Jürgen Schmidhuber
- **Year:** 2024 (ICML 2025)
- **Venue / ID:** ICML 2025 / arXiv:2410.10934
- **URL:** https://arxiv.org/abs/2410.10934
- **Summary:** Extends static LLM-as-a-Judge to Agent-as-a-Judge, giving the evaluator tools to inspect workspace artifacts, run checks, and grade intermediate steps on DevAI (55 realistic AI development tasks with 365 hierarchical requirements). Shows that tool-augmented agentic judges substantially outperform passive LLM judges and approach human expert agreement while giving granular process feedback.
- **Bearing on AKOL:** Suggests that if AKOL uses automated evaluators to label optimization techniques or verify anti-cheating compliance in trajectories, the judge should actively inspect diffs, compiled PTX/IR, and profiler logs rather than reading text transcripts alone.

### 23. trajectory-judge: What Outcome-Only LLM Judges Miss on Agent Trajectories
- **Authors:** Hadi Mohammadi
- **Year:** 2026
- **Venue / ID:** arXiv:2609.00038
- **URL:** https://arxiv.org/abs/2609.00038
- **Summary:** Injects known faults into deterministic agent trajectories and shows that outcome-only LLM judges catch 84% of "loud" faults that break the final answer but only 45% of "silent" faults (where the final outcome survives via flawed steps), while falsely flagging 33% of clean trajectories. Demonstrates that raw recall is misleading (e.g., 34%–76% recall with zero paired discrimination) and shows step-rubric judges lift silent-fault recall to 77% with 0% false alarms at ~3× compute cost.
- **Bearing on AKOL:** Crucial methodological warning if AKOL uses LLM judges to label trajectories (e.g., detecting subtle reward-hacking attempts or profiling-driven vs. guess-and-check edits): AKOL must evaluate judges via paired discrimination against clean traces and use step-level rubrics.

---

## 4. LLM-as-a-Judge for Code Correctness or Performance Without Execution

### 24. CODEJUDGE: Evaluating Code Generation with Large Language Models
- **Authors:** Weixi Tong, Tianyi Zhang
- **Year:** 2024
- **Venue / ID:** EMNLP 2024 / arXiv:2410.02184
- **URL:** https://arxiv.org/abs/2410.02184
- **Summary:** Proposes an execution-free, test-free code evaluation framework using structured "slow thinking" prompts (step-by-step code summarization and taxonomy-guided fault localization) to judge semantic correctness. Outperforms prior execution-free neural and LLM metrics across datasets and languages, with Llama-3-8B-Instruct under CodeJudge surpassing GPT-3.5-based evaluation baselines.
- **Bearing on AKOL:** Establishes the baseline execution-free correctness judge against which AKOL's real execution-based hidden judge API can be contrasted, and is relevant if AKOL studies execution-free screening of candidate kernels.

### 25. CodeJudgeBench: Benchmarking LLM-as-a-Judge for Coding Tasks
- **Authors:** Hongchao Jiang, Yiming Chen, Yushi Cao, Hung-yi Lee, Robby T. Tan
- **Year:** 2025
- **Venue / ID:** arXiv:2507.10535
- **URL:** https://arxiv.org/abs/2507.10535
- **Summary:** Benchmarks 26 LLM-as-a-Judge models across code generation, code repair, and unit test generation without execution. Finds that reasoning ("thinking") models dramatically outperform non-thinking models—even 8B thinking models (Qwen3-8B) beat 70B dedicated judge models—and that pairwise comparisons outperform pointwise scoring, though positional biases persist.
- **Bearing on AKOL:** Explains why execution-free judging of code remains sensitive to judge model class and prompt format, reinforcing why AKOL's ground-truth evaluation must remain execution-based while informing pairwise LLM-judge baselines for qualitative code/trajectory comparison.

### 26. Rethinking Code Refinement: Learning to Judge Code Efficiency
- **Authors:** Minju Seo, Jinheon Baek, Sung Ju Hwang
- **Year:** 2024
- **Venue / ID:** Findings of EMNLP 2024 / arXiv:2410.22375
- **URL:** https://arxiv.org/abs/2410.22375
- **Summary:** Shows that neither LLM-refined nor human-refined code is reliably faster than the original implementation, motivating execution-free efficiency judging to avoid expensive profiling of every candidate. Trains a code-LM pairwise judge to classify which implementation is faster and predict relative speedup without executing either program, significantly outperforming prompting baselines across languages and refinement iterations.
- **Bearing on AKOL:** Directly tests the hypothesis of execution-free performance judging; provides a natural counterpoint to AKOL, where hardware microarchitectural effects (warp occupancy, bank conflicts, register spilling) make static speedup prediction far harder than algorithmic Big-O judging.

### 27. Don't Judge Code by Its Cover: Exploring Biases in LLM Judges for Code Evaluation
- **Authors:** Jiwon Moon, Yerin Hwang, Dongryeol Lee, Taegwan Kang, Yongil Kim, Kyomin Jung
- **Year:** 2026
- **Venue / ID:** Findings of EACL 2026 / arXiv:2505.16222
- **URL:** https://arxiv.org/abs/2505.16222
- **Summary:** Tests reference-free LLM code judges across five programming languages (C++, Python, Java, JavaScript, Go) under six non-functional perturbations: Authority, Reverse Authority, Self-Declared Correctness, Misleading Task, Variable Change, and Illusory Complexity. Finds every tested LLM judge is systematically skewed by superficial comments, formatting, and complexity illusions—and prompting judges to generate test cases first fails to remove these biases.
- **Bearing on AKOL:** Exposes a critical threat to C1 if LLM judges were ever used to evaluate or compare code across CUDA C++, Julia, and Triton, since low-level CUDA boilerplate triggers "illusory complexity" bias compared to concise Triton/Julia code.

### 28. CoRe: Benchmarking LLMs Code Reasoning Capabilities through Static Analysis Tasks
- **Authors:** Danning Xie, Mingwei Zheng, Xuwei Liu, Jiannan Wang, Chengpeng Wang, Lin Tan, Xiangyu Zhang
- **Year:** 2025
- **Venue / ID:** NeurIPS 2025 (Datasets & Benchmarks Spotlight) / arXiv:2507.05269
- **URL:** https://arxiv.org/abs/2507.05269
- **Summary:** Introduces a 12,553-instance human-verified benchmark testing LLM static code reasoning across data dependency, control dependency, and information flow in C/C++, Java, and Python. Finds frontier LLMs handle simple local dependencies but break down on multi-step semantic reasoning, backward dependencies, and complex control flow, frequently getting final answers right via "superficial execution" rather than genuine state tracking.
- **Bearing on AKOL:** Explains mechanically why execution-free LLM judges cannot reliably verify complex GPU kernel transformations (shared-memory aliasing, barrier dependencies, index arithmetic) and underscores the value of AKOL's live bash + profiling feedback loop.

---

## 5. Formal Verification Helping LLM Code Optimization & Verified Compilers

### 29. Alive2: Bounded Translation Validation for LLVM
- **Authors:** Nuno P. Lopes, Juneyoung Lee, Chung-Kil Hur, Zhengyang Liu, John Regehr
- **Year:** 2021
- **Venue / ID:** PLDI 2021 / DOI: 10.1145/3453483.3454030
- **URL:** https://dl.acm.org/doi/10.1145/3453483.3454030
- **Summary:** Presents Alive2, a fully automatic, zero-false-alarm bounded translation validator for LLVM IR using SMT solving (Z3) and bounded loop unrolling to check refinement between unoptimized and optimized IR without modifying the compiler. Running Alive2 over LLVM's test suite uncovered 47 previously unknown compiler bugs (28 fixed at publication) and yielded 8 clarifications to the LLVM Language Reference.
- **Bearing on AKOL:** Forms the foundational translation-validation paradigm now paired with LLM optimizers; because CUDA (NVVM), Julia (`CUDA.jl`/GPUCompiler), and Triton all lower through LLVM IR/PTX, Alive2-style validation highlights a shared cross-language verification substrate.

### 30. LLM-Vectorizer: LLM-based Verified Loop Vectorizer
- **Authors:** Jubi Taneja, Avery Laird, Cong Yan, Madan Musuvathi, Shuvendu K. Lahiri
- **Year:** 2025
- **Venue / ID:** CGO 2025 / DOI: 10.1145/3696443.3708929 / arXiv:2406.04693
- **URL:** https://arxiv.org/abs/2406.04693
- **Summary:** Pairs a finite-state-machine multi-agent LLM loop with test feedback and Alive2 bounded translation validation (augmented with C-level unrolling and spatial case splitting) to synthesize verified AVX2 SIMD vectorizations of scalar C loops. Achieves 1.1× to 9.4× speedups over GCC, Clang, and ICC while formally verifying 38.2% of generated vectorizations on the TSVC benchmark.
- **Bearing on AKOL:** Landmark proof-of-concept for an AKOL-like verified optimization extension: replacing or augmenting AKOL's empirical correctness oracle with SMT translation validation closes the testing-soundness gap.

### 31. LLVM Translation Validation Automated with Large Language Models and Lean (Trivet)
- **Authors:** Chunhao Liao, Hongxu Xu, Xintong Zhou, Yizhou Zhang, Chengnian Sun
- **Year:** 2026
- **Venue / ID:** arXiv:2609.19583
- **URL:** https://arxiv.org/abs/2609.19583
- **Summary:** Introduces Trivet, which overcomes Alive2's bounded-unrolling and fixed-bitwidth limits by generating structured Lean 4 proof scaffolds for LLVM source/target refinement, discharging routine obligations deterministically, and using LLMs to fill transformation-specific proof holes checked by the Lean kernel. On 148 LLVM transformations, Trivet verified or refuted 147—including 60 symbolic-bitwidth cases, 27 loop transformations, and 10 valid fixed-bitwidth cases where Alive2 timed out—while proof scaffolding cut proof time by 75.9% and monetary cost by 88%.
- **Bearing on AKOL:** Shows how interactive theorem proving (Lean) + LLM agents can verify unbounded loop optimizations where SMT times out, pointing to a rigorous future extension of AKOL's hidden judge.

### 32. Minotaur: A SIMD-Oriented Synthesizing Superoptimizer
- **Authors:** Zhengyang Liu, Stefan Mada, John Regehr
- **Year:** 2024
- **Venue / ID:** OOPSLA 2024 / DOI: 10.1145/3689766 / arXiv:2306.00229
- **URL:** https://arxiv.org/abs/2306.00229
- **Summary:** Builds an LLVM-level synthesizing superoptimizer targeting integer and floating-point SIMD sequences where every candidate rewrite is formally verified via Alive2/SMT before acceptance. Delivers an average 7.3% speedup (up to 13%) on GMP and 1.5% average (up to 4.5%) on SPEC CPU 2017 on Intel Cascade Lake, with multiple discovered peephole optimizations upstreamed into LLVM.
- **Bearing on AKOL:** Provides a classical verified-superoptimization baseline against which LLM coding agents can be positioned: superoptimizers excel at local verified peepholes, whereas AKOL tests whether LLM agents discover global algorithmic and memory-hierarchy restructurings.

### 33. Equality Saturation Guided by Large Language Models (LGuess)
- **Authors:** Wentao Peng, Ruyi Ji, Yingfei Xiong
- **Year:** 2025
- **Venue / ID:** EGRAPHS 2025 (PLDI Workshop) / arXiv:2511.00403
- **URL:** https://arxiv.org/abs/2511.00403
- **Summary:** Addresses the complementary weaknesses of LLMs (unsound multi-step rewrites) and equality saturation (e-graph blowup) by placing an e-graph layer between the LLM and formal rewrite rules. Queries the LLM only for high-level rewrite "checkpoints" (guided by a learned probabilistic extractor) while the e-graph synthesizes sound low-level rewrite chains between checkpoints, outperforming both standalone e-graphs and direct LLM rewriting on multivariable polynomial factorization.
- **Bearing on AKOL:** Illustrates a promising neuro-symbolic extension to AKOL's bare-agent paradigm: letting an LLM agent propose high-level kernel transformation checkpoints while a verified rewrite engine guarantees semantic preservation.

### 34. Verified Code Generation for the Polyhedral Model
- **Authors:** Nathanaël Courant, Xavier Leroy
- **Year:** 2021
- **Venue / ID:** POPL 2021 / DOI: 10.1145/3434321
- **URL:** https://dl.acm.org/doi/10.1145/3434321
- **Summary:** Provides the first formalization and machine-checked Coq proof of semantic preservation for a polyhedral code generator translating polyhedral loop schedules (tiling, skewing, fusion, permutation) back into executable sequential loop nests. Bridges high-level affine loop optimization with CompCert-style verified compilation.
- **Bearing on AKOL:** Establishes the formal verification baseline for affine/stencil loop-nest transformations that AKOL agents routinely attempt manually in CUDA C++, Julia, and Triton.

### 35. A Verified Compiler for a Functional Tensor Language (ATL)
- **Authors:** Amanda Liu, Gilbert Louis Bernstein, Adam Chlipala, Jonathan Ragan-Kelley
- **Year:** 2024 (building on POPL 2022, DOI: 10.1145/3498717)
- **Venue / ID:** PLDI 2024 / DOI: 10.1145/3656390
- **URL:** https://dl.acm.org/doi/10.1145/3656390
- **Summary:** Mechanizes in Coq the first end-to-end correctness proof for lowering ATL—a purely functional tensor language where scheduling optimizations are verified source-to-source rewrites achieving Halide-parity speed—down to imperative loop nests. In proving lowering sound, the authors discovered a subtle soundness bug in their earlier POPL 2022 truncation-reshape lowering and resolved it via a new safety-enforcing type system.
- **Bearing on AKOL:** Directly connects to AKOL's abstraction-level question (C1): high-level functional/scheduling languages restrict expressible bugs by construction while automating lowering, highlighting the trade-off between language abstraction safety and low-level control.

### 36. TensorRight: Automated Verification of Tensor Graph Rewrites
- **Authors:** Jai Arora, Sirui Lu, Devansh Jain, Tianfan Xu, Farzin Houshmand, Phitchaya Mangpo Phothilimthana, Mohsen Lesani, Praveen Narayanan, Karthik Srinivasa Murthy, Rastislav Bodik, Amit Sabne, Charith Mendis
- **Year:** 2025
- **Venue / ID:** POPL 2025 / DOI: 10.1145/3704865 / arXiv:2511.17838
- **URL:** https://arxiv.org/abs/2511.17838
- **Summary:** Introduces the first fully automated verifier for tensor graph rewrites across arbitrary, unbounded tensor ranks and sizes using an aggregated-axis DSL and a rank-bound reduction to SMT symbolic execution. Verified 115 of 175 real-world rewrite rules from Google XLA's algebraic simplifier in full generality, compared to only 18 expressible by prior bounded verifiers.
- **Bearing on AKOL:** Shows how automated unbounded verification can validate high-level tensor/operator algebraic rewrites, complementing low-level kernel equivalence checkers for AKOL's novel tensor/stencil tasks.

### 37. Equivalence Checking of ML GPU Kernels (Volta)
- **Authors:** Benjamin Driscoll, Kshitij Dubey, Anjiang Wei, Neeraj Kayal, Rahul Sharma, Alex Aiken
- **Year:** 2025 (rev. 2026)
- **Venue / ID:** arXiv:2511.12638
- **URL:** https://arxiv.org/abs/2511.12638
- **Summary:** Introduces Volta, the first automated equivalence checker targeting PTX-level ML GPU kernels with massive thread parallelism and fine-grained synchronization, proving soundness and (for a practical kernel class) completeness. Verifies hand-written, compiler-optimized, and LLM-optimized kernels—including GEMM, convolutions, and FlashAttention—typically within 10 minutes.
- **Bearing on AKOL:** Because Volta operates at the PTX assembly level, it is directly usable as a language-agnostic formal correctness oracle across CUDA C++, Julia CUDA.jl, and Triton—all of which compile to PTX (C1/C2).

### 38. ProofWright: Towards Agentic Formal Verification of CUDA
- **Authors:** Bodhisatwa Chatterjee, Drew Zagieboylo, Sana Damani, Srimat Hari, Christoforos Kozyrakis
- **Year:** 2025 (rev. 2026)
- **Venue / ID:** arXiv:2511.12294
- **URL:** https://arxiv.org/abs/2511.12294
- **Summary:** Builds an agentic verification loop integrating static analysis, VerCors deductive concurrency verification, and theorem proving to automatically check memory safety, thread safety, and semantic equivalence of LLM-generated CUDA kernels. Evaluated on KernelBench L1, ProofWright verified safety for 74% of LLM-generated kernels in ~3 minutes per kernel on average and caught subtle bugs missed by runtime testing.
- **Bearing on AKOL:** Demonstrates that formal safety/equivalence verification is fast enough (~3 min/kernel) to become a realistic post-hoc audit layer—or an explicit "verified speedup" tier—inside AKOL.

### 39. Proving LLM-Generated GPU Kernels Correct and Safe: Floating-Point Verification in Lean and VerCors
- **Authors:** Archibald Browne, Eugene Lee, Cristopher Salvi
- **Year:** 2026
- **Venue / ID:** arXiv:2610.24548
- **URL:** https://arxiv.org/abs/2610.24548
- **Summary:** Uses an LLM proof-synthesis agent paired with Velvet (a Dafny-style imperative verifier embedded in Lean 4) to formally prove `Float32` semantic equivalence between high-level PyTorch specifications and LLM-generated CUDA kernels directly inside the Lean kernel, while simultaneously proving data-race freedom and thread safety in VerCors. Eliminates reliance on loose numerical tolerances that mask subtle floating-point and edge-case bugs.
- **Bearing on AKOL:** Highlights an open issue in GPU optimization benchmarks (AKOL included): floating-point reassociation (e.g., fused multiply-add, tree reductions) can trade bit-exactness for speed, and Lean+VerCors shows how to separate valid numerical optimizations from silent bugs.

### 40. RESOLVE: Language-Agnostic Validation of GPU Kernels Through Testing, Reduction, and Proof
- **Authors:** Ashkan Vedadi Gargary, Guido Martínez, Sebastian Burckhardt, Gabriel Ebner, Abhinav Jangda, Madan Musuvathi, Tyler Sorensen
- **Year:** 2026
- **Venue / ID:** arXiv:2610.05683
- **URL:** https://arxiv.org/abs/2610.05683
- **Summary:** Combines timing-perturbation binary instrumentation (to flush out data races), agentic concurrency reduction (preserving bitwise output while simplifying proof obligations), and formal real-number equivalence proofs in F\*/Pulse directly over compiled NVIDIA GPU binaries. Proved equivalence across fused GEMMs written in three different languages/frameworks (CUTLASS, Triton, Gluon), uncovered four previously unreported issues (two confirmed bugs) in complex mega-kernels, and enabled LLM agents to repair them with minimal slowdown.
- **Bearing on AKOL:** Arguably the strongest formal-methods blueprint for AKOL's multi-language setting: operating at the compiled NVIDIA binary level makes validation genuinely language-agnostic across CUDA C++, Julia CUDA.jl, and Triton (C1/C2).

---

## Top 8 Most Relevant

1. **KernelBench-Verified: Do LLM-Generated Kernels Actually Beat PyTorch?** (Zhang et al., 2026, `arXiv:2607.16241`) — Directly exposes reward hacking, weak baselines, memory bloat, and hidden-distribution failures in LLM GPU kernel benchmarks; must-cite foundation for AKOL's hidden judge API and C2 baseline rigor.
2. **Establishing Best Practices for Building Rigorous Agentic Benchmarks** (Zhu et al., 2025, `arXiv:2507.02825`) — Supplies the Agentic Benchmark Checklist (ABC) for task and outcome validity, giving AKOL an auditable validity standard for reviewers.
3. **Model or Scaffold? Decomposing the Ability of AI Coding Agents with Explanatory Item Response Theory** (Bulut, 2026, `arXiv:2611.41619`) — Provides the exact cross-classified mixed-effects methodology AKOL can repurpose to partition speedup variance across Model, Language/Abstraction Level, and Twin vs. Textbook tasks (C1/C3).
4. **Can Coding-Agent Leaderboards Tell Whether a Harness Advantage Is Model-Specific?** (Tan et al., 2026, `arXiv:2612.00693`) — Demonstrates why incomplete leaderboard matrices fail to isolate interactions and prescribes the full crossed factorial + task-paired difference-in-differences design AKOL can claim as a methodological strength.
5. **The SWE-Bench Illusion: When State-of-the-Art LLMs Remember Instead of Reason** (Liang et al., 2025, `arXiv:2506.12286`) — Anchors AKOL's twin-task paradigm (textbook kernel vs. authored novel twin) in the broader contamination/memorization literature and suggests zero-context memorization probes.
6. **Failure as a Process: An Anatomy of CLI Coding Agent Trajectories** (Zhao et al., 2026, `arXiv:2607.09510`) — Directly models bash/CLI agent sessions via early onset, epistemic dominance, and irreversibility lags—ideal for coding AKOL's optimization trajectories and explaining *why* agents fail to reach speed-of-light (C3).
7. **trajectory-judge: What Outcome-Only LLM Judges Miss on Agent Trajectories** (Mohammadi, 2026, `arXiv:2609.00038`) — Establishes strict paired-discrimination and step-rubric requirements if AKOL uses LLM judges to label agent strategies, profiling habits, or subtle reward-hacking attempts.
8. **RESOLVE: Language-Agnostic Validation of GPU Kernels Through Testing, Reduction, and Proof** (Gargary et al., 2026, `arXiv:2610.05683`) — Shows how binary-level race detection + reduction + formal proof validates GPU kernels across distinct front-end languages (CUTLASS, Triton, Gluon), pointing directly to a future formally verified tier for AKOL across CUDA C++, Julia, and Triton.

---

## Gaps: What Nobody Seems to Have Done

1. **Controlled Cross-Abstraction GPU Kernel Optimization Under One Agent Harness (C1 & C2):** Existing GPU kernel benchmarks evaluate single languages (primarily CUDA or Triton against PyTorch) and rarely normalize for compiler-supplied optimizations, language-level safety/ergonomics, or equalized naive baselines across *three distinct abstraction tiers* (explicit low-level CUDA C++, metaprogrammable high-level Julia CUDA.jl, and block-level DSL Triton) inside an identical live bash session. Nobody has rigorously separated *language/compiler leverage* from *agent optimization skill* using fraction-of-speed-of-light and mixed-effects variance decomposition.
2. **Authored Textbook-vs.-Novel Twin Pairs for Performance Optimization (C3):** Contamination studies (`SWE-Bench Illusion`, `LiveCodeBench`, `Evaluating Harmful Memorization`, `Reasoning or Reciting?`) focus almost exclusively on functional correctness or bug-fixing patches—not on *performance optimization*, where an agent can memorize canonical CUDA/Triton schedules (e.g., standard FlashAttention or textbook GEMM tiling) yet fail to derive hardware-optimal schedules for an authored novel twin with identical roofline characteristics.
3. **Process-Oriented Trajectory Taxonomies for Performance-Tuning Agents:** Trajectory analyses (`Failure as a Process`, `Understanding SWE Agents`, `MAST`, `AgentDebug`) categorize functional bug-fixing and general tool-use failures, not *iterative hardware-performance optimization* loops (e.g., whether agents actually run/interpret profilers like `ncu`, form roofline hypotheses, avoid premature micro-optimization, or exhibit different exploration pathologies in CUDA vs. Julia vs. Triton).
4. **Execution-Free LLM Judging of GPU Kernel Performance and Hardware Bottlenecks:** Execution-free efficiency judges (`Rethinking Code Refinement`) target CPU algorithmic complexity on small competitive-programming snippets, while static-analysis benchmarks (`CoRe`, `Don't Judge Code by Its Cover`) show LLMs struggle with multi-step dependency tracking and suffer from "illusory complexity" bias. Nobody has evaluated whether LLM judges can predict GPU kernel speedups, diagnose memory-vs.-compute bottlenecks, or stay unbiased when comparing verbose CUDA C++ against concise Triton/Julia code.
5. **Cross-Language Formal Verification Integrated Into Live Agent Optimization Budgets:** While `Volta`, `ProofWright`, `Proving LLM-Generated GPU Kernels Correct and Safe`, and `RESOLVE` verify individual CUDA/PTX or fused-GEMM kernels post-hoc, nobody has integrated language-agnostic PTX/binary formal equivalence checking directly into an interactive coding-agent benchmark loop—or studied whether formal verification feedback changes the speedup frontier differently for CUDA C++ (where race/UB bugs dominate) versus Triton/Julia (where compilers prevent many low-level hazards).
6. **Model × Language-Abstraction Interactions Across Open-Weight vs. Proprietary Agents:** Recent scaffold studies (`Model or Scaffold?`, `The Scaffold Effect`, `SWE-smith`) establish model vs. harness variance on Python SWE tasks, but none test whether open-weight models suffer disproportionate degradation on low-resource GPU ecosystems (like Julia `CUDA.jl`) or low-level memory-management languages (CUDA C++) compared to high-representation DSLs (Triton) under one frozen harness and hidden-judge budget.
