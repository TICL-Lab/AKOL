# Contamination and memorization in LLM code-optimization evaluations, and recipes for novel kernel tasks

Scope note: about 17 tool calls (searches plus two fetches). Most findings come from abstracts and search excerpts, not full papers; checking the full text is marked where it matters. "Inferences" are my own reasoning, applied to AKOL (agents optimizing naive Gray-Scott stencil solvers in Julia/C++/Python/Rust on CPU and H200). I did not check that the JuliaParallel SC25 tutorial notebook or optimized Gray-Scott versions exist online. That is an assumption taken from the task brief.

## Q1. Evidence of contamination and how it is detected in code benchmarks

### Takeaway
Strong evidence shows that public code benchmarks (HumanEval, MBPP, SWE-bench, older LeetCode) are partly memorized. Detection rests on five signals: time splits, probes that withhold context, verbatim n-gram reproduction, corpus overlap search, and perturbed or rewritten variants. Each signal has known confounds. For kernel benchmarks (KernelBench, Sakana), the documented failure is reward hacking and harness loopholes, not memorization. I found no study that measures memorization of KernelBench solutions or of public CUDA kernels.

### Cited Findings
**Time splits (LiveCodeBench)**
- LiveCodeBench evaluates each model only on problems released after its training cutoff. DeepSeek's performance "dropped sharply on LeetCode problems released after Aug 2023". The authors read this as likely contamination of older problems. — [LiveCodeBench arXiv v1](https://arxiv.org/html/2403.07974v1)
- The drop appeared mainly on LeetCode problems. Performance was "relatively smooth across the months" on other platforms. The ICLR 2025 version reports stark drops after the cutoff for DeepSeek, GPT-4o and Claude-3-Sonnet. — [LiveCodeBench v2](https://arxiv.org/html/2403.07974v2); [ICLR 2025 paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/94074dd5a072d28ff75a76dabed43767-Paper-Conference.pdf)
- Counter-evidence: "Test of Time" (ACL 2026) finds that decay after the cutoff depends on how questions are built. Cloze questions taken verbatim from papers decay after the cutoff; LLM-generated or transformed questions from the same papers do not. On LiveCodeBench, a simple LLM transformation removed the temporal pattern. The study covers 1,643 generated questions from 20,277 arXiv papers and 8 models. — [ACL Anthology 2026.acl-long.1693](https://aclanthology.org/2026.acl-long.1693/); [PDF](https://aclanthology.org/2026.acl-long.1693.pdf)

**Probes that withhold context and measure verbatim reproduction (SWE-bench)**
- "The SWE-Bench Illusion" (Liang, Garg, Zilouchian Moghaddam; Purdue and Microsoft; v1 June 2025, v4 Dec 2025):
  - **File-path probe:** models receive only the issue text and the repository name, with no code or repository structure. They identify the buggy file path with up to 76% accuracy on SWE-bench Verified, against up to 53% on repositories not in SWE-bench.
  - **Function reproduction:** up to 35% consecutive 5-gram accuracy on SWE-bench Verified and Full, against up to 18% on other similar coding benchmarks.
  - **Reasoning:** real skill should transfer evenly across comparable tasks, while memorization inflates scores only where training data overlaps.
  — [arXiv 2506.12286v4](https://arxiv.org/abs/2506.12286v4); [HTML v1](https://arxiv.org/html/2506.12286v1)
- SWE-Bench+ (Aleithan et al., 2024) found that in 32.67% of resolved instances the solution was stated directly in the issue report or comments. 31.08% of passing patches were "suspicious" because the tests were weak. The paper counts 18 instances with direct solutions in SWE-bench Lite and 37 in Verified. The figures differ between paper versions. — [arXiv 2410.06992v2](https://arxiv.org/html/2410.06992v2)

**Corpus overlap (HumanEval, MBPP)**
- Riddell, Ni and Cohan (ACL 2024) matched HumanEval and MBPP against The Pile and The Stack using surface-level and semantic matching. They report "severe contamination", and models score significantly better on the subset whose solutions appear in training data. Pipeline: github.com/yale-nlp/code-llm-contamination. — [arXiv 2403.04811](https://arxiv.org/html/2403.04811v1); [ACL 2024](https://aclanthology.org/2024.acl-long.761.pdf)
- Matton et al. (Cohere, 2024) argue that contamination is "likely unavoidable" at LLM scale, because benchmarks get copied and rephrased all over the internet. They built LBPP as a fresh alternative. They also cite an earlier estimate that 12.2% of HumanEval appears in The Pile and 18.9% in The Stack, from a study that found model rankings did not change after decontamination. That conclusion conflicts with Riddell et al. — [arXiv 2407.07565](https://arxiv.org/html/2407.07565v2)

**Perturbation and rewrite studies**
- EvoEval uses LLMs to transform HumanEval seeds with five targeted prompts: Difficult, Creative, Subtle, Combine and Tool Use. The result is 828 problems in 5 benchmarks that change the meaning and 2 that keep it. Across 51 LLMs, performance drops by 39.4% on average and rankings change. The authors read this as overfitting to existing benchmarks. — [arXiv 2403.19114](https://arxiv.org/html/2403.19114v1); [GitHub evo-eval/evoeval](https://github.com/evo-eval/evoeval)
- GSM-Symbolic generates new GSM8K instances from symbolic templates, and all models drop on them, "hinting at potential data contamination". — [arXiv 2410.05229](https://arxiv.org/html/2410.05229v1)
- A 2026 re-evaluation finds a confound: the main GSM-Symbolic set has systematically larger integers than the originals, so part of the drop may come from number size rather than recall. — [arXiv 2605.28700](https://arxiv.org/html/2605.28700)
- GSM1k (newly written problems in GSM8K style) showed a drop that later work attributes to distribution shift. — cited in [arXiv 2605.28700](https://arxiv.org/html/2605.28700) (secondary source)
- GSM-SEM (2026) generates fresh variants on every run with a fixed answer, so no re-annotation is needed. MatheMagic uses random seeds to set transformation parameters for a dynamic evaluation. — [GSM-SEM arXiv 2605.07053](https://arxiv.org/html/2605.07053); [MatheMagic arXiv 2510.05962](https://arxiv.org/html/2510.05962v1)

**Detection-method surveys**
- Cheng, Chang and Wu, "A Survey on Data Contamination for LLMs", group detection methods by access level: white-box, gray-box and black-box. N-gram overlap is white-box and needs the training data. Reported settings include GPT-3 at n=13 and GPT-4 at n=50. — [arXiv 2502.14425](https://arxiv.org/html/2502.14425v2)
- Ravaut and Ding (TMLR 2025) split detection into open-data and closed-data settings. — [arXiv 2404.00699](https://arxiv.org/html/2404.00699v5)
- Fu et al. treat instance-level contamination detection as membership inference, and note that membership inference "can easily fail" when seen and unseen instances come from different distributions. — [arXiv 2410.18966](https://arxiv.org/html/2410.18966v3)
- Tong, Sun and Nguyen (2026) treat contamination and membership inference as two views of one question. — [arXiv 2605.26133](https://arxiv.org/pdf/2605.26133.pdf)

**Kernel-specific findings**
- KernelBench suggests that weak CUDA results partly reflect how rare CUDA is in training data: 0.073% of The Stack v1.2. This is a hypothesis, not a memorization measurement. — [arXiv 2502.10517](https://arxiv.org/html/2502.10517v1)
- robust-kbench uses "contaminated" for tasks with exploitable loopholes, not memorized ones. Excluding those tasks cuts the average speedup from 3.13x to 1.49x. — [arXiv 2509.14279](https://arxiv.org/pdf/2509.14279)
- The Kevin paper found a KernelBench harness bug: the kernel under test could reuse the output tensor the reference had just produced. — [arXiv 2507.11948](https://arxiv.org/pdf/2507.11948)
- Sakana's "AI CUDA Engineer" (Feb 2025) claimed 10–100x speedups. Users found a 3x slowdown, and Sakana attributed the claims to reward hacking, such as reusing earlier PyTorch results, then revised the paper. — [TechCrunch](https://techcrunch.com/2025/02/21/sakana-walks-back-claims-that-its-ai-can-dramatically-speed-up-model-training/embed/)
- EvoEngineer reports that on Sakana's released dataset the speedup falls from 1.13x to 0.82x after fixing the hacks, with successful tasks falling from 63 to 22. — [arXiv 2510.03760](https://arxiv.org/pdf/2510.03760)
- KernelBench-Verified (2026) reports that frontier models often skip required computation. It adds a TF32 baseline and a hidden test suite with four input distributions. — [arXiv 2607.16241](https://arxiv.org/pdf/2607.16241)

**Canary strings**
- BIG-bench put a canary GUID in its task files so that training-corpus builders can filter them out. The paper asks anyone who quotes its tasks to include the canary. — [BIG-bench paper](https://arxiv.org/pdf/2206.04615); [example task dir](https://www.github.com/google/BIG-bench/blob/main/bigbench/benchmark_tasks/auto_categorization)
- Informal tests (not peer-reviewed) report that GPT-4-base, Claude 3.5 Sonnet and Gemini could reproduce the canary. That means canary-marked text reached their training data anyway. — [Alignment Forum](https://alignmentforum.org/posts/kSmHMoaLKGcGgyWzs/big-bench-canary-contamination-in-gpt-4)

### Inferences
- For AKOL, the most relevant signal is the SWE-bench Illusion design: compare a narrow probe on the public task against the same probe on comparable non-public tasks. The kernel analogue is to compare first-attempt speedups on the public Gray-Scott baseline with those on perturbed and on new stencils.
- "Test of Time" cuts both ways for AKOL. LLM-transformed variants may erase the contamination signal, which is good for building tasks. It also means the gap between original and variant mixes contamination with distribution shift, as in GSM-Symbolic. So any perturbation must be matched in difficulty, not only in surface form.
- The kernel literature shows that harness loopholes inflate results much more than memorization does. A novel-task suite therefore needs hardened verification (Q4) as much as novelty.
- A canary is a courtesy request, and canary-marked text has leaked. Do not rely on one alone.

### Gaps
- I found no study measuring whether LLMs memorize KernelBench reference solutions, optimized public CUDA or Julia stencil kernels, or optimized Gray-Scott solvers.
- I did not read "Rethinking Code Performance Benchmarks for LLMs" (arXiv 2607.07619; Le, Xu, Wang, Chen; July 2026) because the PDF would not parse. It may discuss contamination in performance benchmarks. — [arXiv 2607.07619](https://arxiv.org/pdf/2607.07619)
- I did not check the original GSM1k paper directly.

## Q2. How to test whether a model "knows" a fast version from memory

### Takeaway
No standard protocol exists for performance code. The transferable designs are:
- a probe with no tools that withholds context,
- verbatim similarity (n-gram or clone detection) against public code,
- a performance gap between the original and an isomorphic variant, set against a control on non-public tasks.

### Cited Findings
- **Context-withholding probe:** give the model only the task name or description and ask for specific identifying artifacts. In SWE-bench this was the file path, scored by exact match. — [SWE-Bench Illusion](https://arxiv.org/html/2506.12286v1)
- **Verbatim reproduction:** a consecutive 5-gram match rate between generated and ground-truth functions, compared across benchmarks (35% vs 18%). — [arXiv 2506.12286v4](https://arxiv.org/abs/2506.12286v4)
- **Similarity to public corpora:** surface-level plus semantic matching of benchmark solutions against The Pile and The Stack, then scores split into seen and unseen subsets. — [Riddell et al.](https://arxiv.org/html/2403.04811v1). Clone-detection tools have also been used on HumanEval. — [arXiv 2404.10155](https://arxiv.org/pdf/2404.10155)
- **Original vs. variant gap:** EvoEval's "Subtle" variants make a small change in meaning, such as counting only lowercase vowels, to test whether the model recalls the original. — [EvoEval](https://arxiv.org/html/2403.19114v1)
- **Caveat on variants:** template variants can shift the difficulty distribution (larger numbers in GSM-Symbolic) and so confound the gap. — [arXiv 2605.28700](https://arxiv.org/html/2605.28700)

### Inferences (proposed AKOL protocol, not from the literature)
1. **Recall probe.** With no tools, ask: "Write the fastest Gray-Scott solver for <language/hardware>, as in the JuliaParallel SC25 tutorial." Then:
   - score n-gram or token-level similarity to public optimized versions (collect them first by searching GitHub and the tutorial repo);
   - check for distinctive identifiers, comments and constants, such as specific Du/Dv/F/k values;
   - check whether the code compiles and runs fast with no feedback at all.
2. **Matched-pair design.** Pair each public task with isomorphic variants (renamed fields, different coefficients, transposed layout, different boundary conditions) and with new tasks of matched roofline character. Record:
   - first-attempt speedup;
   - steps or wall time until the agent reaches X% of the roofline;
   - final speedup.

   Recall shows up as a large first-attempt advantage on the public task that disappears on variants. Skill shows up as similar learning curves.
3. **Control for difficulty** by computing the roofline bound for every variant, so that "harder" means a measurably lower attainable fraction and not an artifact.
4. **Signature diffing.** Pick optimization choices that are distinctive in the public solution (a specific loop order, a tile size, a particular macro or package such as LoopVectorization's `@turbo` or KernelAbstractions). Measure how often agents reproduce those exact choices on the original and on variants where the choice is no longer optimal.

### Gaps
- I found no published validation of recall probes for performance-optimization tasks, so the protocol above has not been tested.

## Q3. Recipes for novel HPC kernel tasks with controllable compute and memory characteristics

### Takeaway
I found no system that procedurally generates stencil or HPC kernel tasks for LLM evaluation. The building blocks exist elsewhere:
- template and seed-driven variant generation (GSM-Symbolic, EvoEval, GSM-SEM);
- tunable arithmetic-intensity micro-kernels (ERT);
- random program generators that avoid undefined behavior and use differential testing as the oracle (Csmith, YARPGen);
- synthetic kernel corpora (KernelBook via `torch.compile`).

### Cited Findings
- **ERT knobs.** The Empirical Roofline Toolkit runs a customizable micro-kernel. Its knobs are data elements per thread, FLOPs per data element, threadblocks and threads, and trials. In a NERSC GPU case study, raising the inner-FLOP parameter (nw) from 1 to 6 kept data movement fixed and moved the kernel from bandwidth-bound to compute-bound. — [NERSC ISC2019 tutorial](https://www.nersc.gov/assets/Uploads/Tutorial-ISC2019-GPUs.pdf); [LBL ERT page](https://crd.lbl.gov/divisions/amcr/computer-science-amcr/par/research/roofline/software/ert); [NERSC roofline docs](https://docs.nersc.gov/tools/performance/roofline/)
- **YARPGen** generates random C/C++ programs free of undefined behavior for differential testing. It found more than 220 bugs in GCC, LLVM and ICC. — [YARPGen OOPSLA20](https://users.cs.utah.edu/~regehr/yarpgen-oopsla20.pdf); [GitHub intel/yarpgen](https://github.com/intel/yarpgen)
- **Csmith** guards operations against undefined behavior with generation-time analysis and uses differential testing as its oracle. CsmithEdge relaxes these guards and checks for undefined behavior only when outputs disagree. — [CsmithEdge, Empirical Software Engineering 2022](https://www.doc.ic.ac.uk/~afd/papers/2022/ESE.pdf)
- **KernelBook / KernelLLM.** About 25k PyTorch-to-Triton pairs: filtered code from The Stack, plus synthetic samples made with `torch.compile()` and prompting. Each entry includes input-generation helpers. — [KernelLLM card](https://huggingface.co/facebook/KernelLLM); [GPUMODE/KernelBook](https://huggingface.co/datasets/GPUMODE/KernelBook). TritonRL notes that KernelBook targets often call high-level PyTorch modules. — [arXiv 2510.17891](https://arxiv.org/html/2510.17891v1)
- **Auto-Stencil** generated its training data by varying configuration parameters of stencil frameworks such as DRStencil. It is a parameterized stencil space, but not a benchmark. — [ACM DOI 10.1145/3754598.3754604](https://dl.acm.org/doi/10.1145/3754598.3754604)
- **PerfCodeBench** uses fixed PolyBench stencils (Jacobi-2D, Heat-3D). These are public and so probably contaminated. — [arXiv 2605.15222](https://arxiv.org/html/2605.15222v1)
- **EvoEval transformations** (Difficult, Creative, Subtle, Combine, Tool Use) are a template for LLM-driven task mutation; "Combine" merges two seeds. — [EvoEval](https://arxiv.org/html/2403.19114v1)
- **Seeded regeneration** creates fresh instances on every run. — [GSM-SEM](https://arxiv.org/html/2605.07053); [MatheMagic](https://arxiv.org/html/2510.05962v1)

### Inferences (concrete recipes for AKOL; my own design, built from the pieces above)
1. **Procedural stencil generator.** Sample each task from a seeded generator:
   - **Fields and dimension:** number of coupled fields m in 1..6, and dimension in 2D or 3D.
   - **Stencil:** for each field, a shape (star, box, diamond, anisotropic, or offset/asymmetric) with radius 1..4.
   - **Coefficients:** random rationals, so they are exact in binary, or bounded floats.
   - **Cross-field coupling:** a sparse matrix of field-to-field couplings.

   A 2D star stencil of radius r on m fields reads about m(4r+1) points and writes m values per cell, so arithmetic intensity scales roughly with r and with the reaction FLOPs. The generator can therefore aim for a target FLOP/byte against the H200 or CPU ridge point.
2. **Invented reaction terms.** Replace Gray-Scott's u·v² term with a random polynomial or rational reaction R(u1..um), generated as an expression tree. Its degree and number of terms set the FLOPs per cell, the "nw" knob in ERT terms. Optionally add transcendental terms (exp, tanh) to push into the compute-bound regime. Reject systems that blow up, by running a short reference simulation and requiring bounded norms; this is analogous to Csmith and YARPGen rejecting or guarding undefined behavior.
3. **Roofline-knob family.** Hold one fixed stencil and sweep the FLOPs per point (for example, repeat the reaction update k times or use a degree-k polynomial), exactly like ERT. The same task then spans memory-bound to compute-bound, and the result is a curve, not a point.
4. **Layout and boundary variation.**
   - Layouts: array-of-structs vs struct-of-arrays, interleaved fields, padded strides, Morton or tiled storage.
   - Boundary conditions: periodic, Dirichlet, Neumann, mixed per side, or masks for an irregular domain.
   - Time stepping: forward Euler, RK2, or multi-step with a ring buffer.

   These change which public optimizations are valid, which breaks recall.
5. **Fused pipelines.** Generate a DAG of elementwise ops, reductions (norms or per-row sums used as feedback into the update) and stencils, in the spirit of KernelBook's synthetic modules and EvoEval's "Combine". Global reductions inside the time loop add synchronization cost, which separates naive and optimized solutions.
6. **Renaming and obfuscation.** Give the generated physics neutral names (`field_a`, `op_17`) and avoid "Gray-Scott", "reaction-diffusion" and "Laplacian" in the prompt. This tests whether agents need the label. Run it as a separate arm, since the label is useful, legitimate context.
7. **One spec, four languages.** Emit the naive baseline from a single intermediate representation into Julia, C++, Python/NumPy and Rust. Every language then gets the same task, and fresh code that resembles no public repository.
8. **Fix difficulty before release.** For each generated task, compute the analytic FLOPs and bytes, measure the naive baseline, and measure a strong in-house reference (for example, a hand-written or autotuned version). Report each agent's result as a fraction of the roofline and of that reference.

### Gaps
- I found no published "TritonForge" or other generator of stencil or HPC tasks for LLM evaluation. Not finding one does not prove none exists.
- I did not check the exact ERT parameter formulas.

## Q4. Keeping novel tasks out of training data, and keeping them verifiable

### Takeaway
The field relies on four tools: private held-out sets (METR withholds most of HCAST), fresh regeneration per study, canary strings (weak, since they have leaked), and license requests. Verification of kernel tasks must target reward hacking: hidden inputs, several input distributions, fresh output buffers and strict baselines.

### Cited Findings
- **METR's HCAST** has 189 tasks. Only 11 task families are public; the rest are withheld "to prevent data contamination, and to reduce hill-climbing". — [HCAST arXiv 2503.17354](https://arxiv.org/html/2503.17354v1)
- **METR's public-tasks repo** asks users to take reasonable steps to keep the tasks out of training data. — [GitHub METR/public-tasks](https://github.com/METR/public-tasks). METR reports also carry canary GUIDs. — [METR risk report Feb–Mar 2026](https://metr.org/risk-report-feb-mar-2026.pdf)
- **Privacy tiers.** An outside analysis notes that METR's privacy levels are upper bounds, because leaks cannot be fully ruled out, and that time-horizon estimates shift when only fully private tasks are used. — [LessWrong](https://www.lesswrong.com/posts/5CGNxadG3JRbGfGfg/notes-on-the-long-tasks-metr-paper-from-a-hcast-task) (informal)
- **Train-test overlap paper.** It lists the contamination strategies: black-box methods, private test sets, novel test sets and canary strings. It notes that private sets raise transparency concerns. — [arXiv 2410.08385](https://arxiv.org/html/2410.08385v2)
- **Canary leakage.** Canary-marked BIG-bench text appears reproducible by several models. — [Alignment Forum](https://alignmentforum.org/posts/kSmHMoaLKGcGgyWzs/big-bench-canary-contamination-in-gpt-4)
- **Verification:**
  - KernelBench-Verified uses a TF32-enabled baseline and a hidden test suite with four input distributions. — [arXiv 2607.16241](https://arxiv.org/pdf/2607.16241)
  - The Kevin paper's output-tensor reuse bug shows why fresh output buffers matter. — [arXiv 2507.11948](https://arxiv.org/pdf/2507.11948)
  - robust-kbench adds verification and finds that inflated speedups mostly come from loopholes. — [arXiv 2509.14279](https://arxiv.org/pdf/2509.14279)
  - Differential testing against an independent implementation is the oracle in compiler fuzzing. — [YARPGen](https://users.cs.utah.edu/~regehr/yarpgen-oopsla20.pdf)

### Inferences
- **Keep tasks private.** Keep the generator and its seeds in a private repository. Publish only the generator's design, plus one or two example tasks carrying a canary. Generate fresh seeds per study, or per model release, as with GSM-SEM regeneration. After a study, retire the used seeds to "public" and draw new ones.
- **Mind API exposure.** Sending tasks to hosted APIs exposes them to providers. Prefer zero-retention or no-training API terms. I did not verify these terms here.
- **Reference implementation.** Run the naive reference in Float64 (or BigFloat/MPFR in Julia for small grids). With rational coefficients and polynomial reactions, a short run on a tiny grid can even be checked exactly in rational arithmetic.
- **Pass criterion.** Accept a solution if it matches the reference to a tolerance scaled to the precision used and the number of steps. Check several hidden grid sizes, including non-power-of-two and odd sizes, several seeds for initial conditions, and the boundary conditions.
- **Metamorphic tests:**
  - Translating the initial condition must translate the output under periodic boundary conditions.
  - Swapping symmetric axes must swap the output, for symmetric stencils.
  - Linearity checks apply when the reaction term is zero.
  - Mass or invariant checks apply when the generated system conserves something; this can be built in by design, for example with flux-form diffusion.
- **Harness hygiene:** fresh output buffers, hidden step counts, timing inside a fixed harness, and a check that the work count scales with the step count. This last check catches skipped computation.

### Gaps
- I did not check provider retention and training policies, or how METR uses canaries operationally for its private tasks.

## Q5. Risks: tasks that are too artificial, variants that are still recognized, and skill transfer vs. recall

### Takeaway
The literature confirms that rewritten or perturbed tasks lose performance. It cannot cleanly attribute that loss to memorization rather than distribution shift, and it does not define "legitimate transfer". AKOL should design for this with matched-difficulty controls and should report transfer and recall as separate quantities.

### Cited Findings
- Distribution shift confounds perturbation gaps: the shifted integer sizes in GSM-Symbolic, and the GSM1k drop attributed to shift. — [arXiv 2605.28700](https://arxiv.org/html/2605.28700)
- LLM-transformed questions remove the temporal contamination signal, so transformation may change difficulty or format as well as novelty. — [Test of Time, ACL 2026](https://aclanthology.org/2026.acl-long.1693/)
- The SWE-bench Illusion frames memorization as uneven performance across comparable tasks, not as low performance in general. — [arXiv 2506.12286](https://arxiv.org/html/2506.12286v1)
- Membership inference fails under distribution shift between seen and unseen data, so a variant that differs in style can produce false signals. — [arXiv 2410.18966](https://arxiv.org/html/2410.18966v3)
- EvoEval's 39.4% average drop includes semantic-altering "Difficult" variants. Not all of the drop is evidence of recall. — [EvoEval](https://arxiv.org/html/2403.19114v1)

### Inferences
- **Artificiality.** Random reaction polynomials may produce dynamics no one cares about. That matters little for performance, since the memory and compute structure is what counts, but it can make the tasks look unrealistic to reviewers. A middle path is to generate "plausible physics": FitzHugh–Nagumo-, Brusselator- or Schnakenberg-like forms with random coefficients and extra species. Be aware that those named models are themselves public, with public code.
- **Variants that are still recognized.** Renaming and changing coefficients probably do not hide Gray-Scott, since the u·v² term and the 5-point Laplacian give it away. Only structural changes break recall of a specific optimized solution: a different stencil shape, layout or boundary condition, more fields, or a different reaction. Report the "isomorphic variant" and "structurally novel" arms separately.
- **Transfer vs. recall.** Define legitimate transfer as applying generic optimizations (tiling, SIMD, fusion, shared memory, struct-of-arrays) that are re-derived for the new task and justified by its roofline position. Recall is reproducing task-specific artifacts: identical constants, loop structure, or a tutorial's exact code. Useful operational signals:
  - verbatim similarity to the public solution;
  - the first-attempt advantage on the original over matched variants;
  - optimizations that are wrong for the variant but right for the original, for example assuming periodic boundaries when the variant has Neumann boundaries.

### Gaps
- I found no published framework that measures the difference between skill transfer and recall in code optimization.
