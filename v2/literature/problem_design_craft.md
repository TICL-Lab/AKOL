# The Craft of Designing Clean, Novel, Anti-Memorization Problems

> **Verification Note:** Every principle, quote, paraphrase, and URL below comes exclusively from primary pages fetched and read directly during this research session (see Part E). Several items named in the prompt could not be opened directly—specifically **Titu Andreescu** and **Arthur Engel** books (no open full text fetched), **ACM Gordon Bell Prize** (`awards.acm.org`, HTTP 403), **Open Kernel Challenge** (`openkernelchallenge.dev/rules`, client-side JS app returning empty body on direct fetch), and **Bruce Reznick's** standalone Putnam PDF (`faculty.math.illinois.edu/~reznick/putnam.pdf`, HTTP 502)—and are therefore excluded from citations or marked **UNVERIFIED** (Reznick is cited only where quoted verbatim inside Evan Chen's opened handout).

---

## Part A: 22 Concrete Design Principles from Practitioner Sources

### I. Ideation, Aesthetics, and Statement Craft

1. **Treat problem design as a deliberate balance of Art (aesthetics) and Science (discrimination power).**
   - **Source:** Evan Chen, *From the Author's Side: Thoughts on Problem Writing* (2021), [web.evanchen.cc/handouts/ProblemWrite/ProblemWrite.pdf](https://web.evanchen.cc/handouts/ProblemWrite/ProblemWrite.pdf)
   - **Quote:** *"The Art is making the problem aesthetically attractive. The Science is making the problem a good separator."* Chen also quotes the Putnam committee greeting letter: *"any problem solved by only one or two contestants is a failure, no matter how beautiful it might be."*

2. **Make statements vivid, natural, and short enough that solvers immediately want to play with them.**
   - **Source:** Putnam Problems Committee greeting letter, quoted in Evan Chen, *From the Author's Side: Thoughts on Problem Writing* (2021), [web.evanchen.cc/handouts/ProblemWrite/ProblemWrite.pdf](https://web.evanchen.cc/handouts/ProblemWrite/ProblemWrite.pdf)
   - **Quote:** *"I want to see contestants leave the Putnam whistling the problems. They should be vivid and striking enough to be shared with roommates and teachers."* Chen adds: *"Walls of text or dense notation are generally not desirable; one-sentence problems are often inviting."*

3. **Never sacrifice mathematical quality or naturalness just to guarantee synthetic novelty.**
   - **Source:** Bruce Reznick, quoted in Evan Chen, *From the Author's Side: Thoughts on Problem Writing* (2021), [web.evanchen.cc/handouts/ProblemWrite/ProblemWrite.pdf](https://web.evanchen.cc/handouts/ProblemWrite/ProblemWrite.pdf)
   - **Quote:** *"This leads to a tradeoff between familiarity and quality... It would be easy to write an exam with twelve highly convoluted, certifiably original, and thoroughly uninteresting problems."*

4. **Retire "signature tricks" once they enter the standard playbook and solvers regurgitate them from memory.**
   - **Source:** Evan Chen, *From the Author's Side: Thoughts on Problem Writing* (2021), [web.evanchen.cc/handouts/ProblemWrite/ProblemWrite.pdf](https://web.evanchen.cc/handouts/ProblemWrite/ProblemWrite.pdf)
   - **Quote:** *"Vieta jumping was a really beautiful trick the first time it appeared... But it garnered the universal contempt of the olympiad community after appearing repeatedly on contests until 2010 or so, to the point that contestants simply regurgitated the trick from memory. The first serving of a cake may be delicious; the tenth is probably not."*

5. **Build up from a rich structure, then tear down every auxiliary object not required in the statement.**
   - **Source:** Evan Chen, *Writing Olympiad Geometry Problems* (2015), [web.evanchen.cc/handouts/Writing-Oly-Geo/Writing-Oly-Geo.pdf](https://web.evanchen.cc/handouts/Writing-Oly-Geo/Writing-Oly-Geo.pdf)
   - **Quote:** *"Once you are happy with what you have, you have a nontrivial statement and probably several things that are equivalent to it. Pick the one that is most elegant (or hardest), and erase auxiliary points you added that are not needed for the problem statement... Or shorter yet: build up, then tear down."*

6. **Eliminate "elephant traps" and artificial, misleading disguises that lure competent solvers into sterile dead ends.**
   - **Source:** Geoff Smith, *52nd IMO 2011 Observations* (2011), [www.imo-register.org.uk/2011-report-geoff.html](https://www.imo-register.org.uk/2011-report-geoff.html); Evan Chen, *IMO 2019* (2019), [blog.evanchen.cc/imo-2019/](https://blog.evanchen.cc/imo-2019/)
   - **Quote:** Smith warns of IMO 2011 Shortlist G1: *"G1 contains an elephant trap into which at least half the IMO is likely to fall: it is a very easy matter to look at the diagram, write down some attractive algebraic consequences... until you get stuck."* Chen similarly critiques IMO 2019/3 for lumping weak graph hypotheses into *"a misleading way, by specifying 1010 vertices of degree 1009 and 1009 vertices of degree 1010"* that *"hides the true nature of the problem."*

7. **Compose multiple orthogonal ideas rather than testing a single named technique or textbook data structure.**
   - **Source:** Joshua Andersson, *An introduction to problemsetting*, in *ICPC CLI Symposium Library* (2025), [symposium.cli.u.icpc.global/wp-content/uploads/2025/09/Library.pdf](https://symposium.cli.u.icpc.global/wp-content/uploads/2025/09/Library.pdf); Elliot Glazer et al., *FrontierMath* (2024/2025), [arxiv.org/html/2411.04872](https://arxiv.org/html/2411.04872)
   - **Quote / Paraphrase:** Andersson states that for strong contestants a problem *"Should bring a new idea"* and *"should not just be a single technique or data structure."* FrontierMath specifies that problems must build on existing ideas *"either through clever adaptations that substantially transform the original concepts, or through innovative combinations of multiple ideas that obscure their origins."*

---

### II. Anti-Memorization, Anti-Guessing, and Cognitive Framing

8. **Design problems so that "easily guessable" heuristics and brute-force searches systematically fail.**
   - **Source:** Benjamin Burton, *IOI Presentation Slides* (n.d.), [benburton.org/pdf-projector/ioi.pdf](https://benburton.org/pdf-projector/ioi.pdf); François Chollet et al., *ARC-AGI-2* (2025), [arxiv.org/html/2505.11831](https://arxiv.org/html/2505.11831)
   - **Quote:** Burton advises: *"Establish a history of making the 'easily guessable' solutions wrong: Maybe not all the time, but certainly most of the time."* In ARC-AGI-2, Chollet et al. show that *"49% of the [ARC-AGI-1] Private Evaluation set was successfully solved by at least one team"* using *"variations of brute-force program search,"* concluding that a robust benchmark *"should ideally minimize susceptibility to such non-generalizable solution strategies."*

9. **Enforce quantitative guessproofness (<1% chance of guessing without doing the core work) and kill "engineer's induction."**
   - **Source:** Elliot Glazer et al., *FrontierMath* (2024/2025), [arxiv.org/html/2411.04872](https://arxiv.org/html/2411.04872); Evan Chen, *FrontierMath* blog post (2024), [blog.evanchen.cc/frontiermath/](https://blog.evanchen.cc/frontiermath/)
   - **Quote:** FrontierMath sets a quantitative threshold: *"As a rule of thumb, we require that there should not be a greater than 1% chance of guessing the correct answer without doing most of the work that one would need to do to 'correctly' find the solution."* Chen observes that *"the organizers were pretty ruthless about rejecting problems for which they felt it was possible to guess the answer with engineer's induction."*

10. **When benchmarking tool-using AI, keep creative insight while inverting pencil-and-paper limits—replace proofs with computable, verifiable targets.**
    - **Source:** Evan Chen, *FrontierMath* blog post (2024), [blog.evanchen.cc/frontiermath/](https://blog.evanchen.cc/frontiermath/)
    - **Quote:** *"When you're setting a problem for a competition like the IMO or Putnam, three properties... are: It should require creative insight... It should not take a lot of implementation... It should be elementary... The FrontierMath benchmark... keep[s] the first requirement, but outright invert[s] the second and third requirement... 'write a proof' is replaced by 'implement an algorithm in code'."*

11. **Measure skill-acquisition efficiency over explicit, bounded priors—not crystallized recall.**
    - **Source:** François Chollet, *On the Measure of Intelligence* (2019), [arxiv.org/pdf/1911.01547](https://arxiv.org/pdf/1911.01547); ARC Prize Foundation, *Announcing ARC-AGI-2* (2025), [arcprize.org/blog/announcing-arc-agi-2-and-arc-prize-2025](https://arcprize.org/blog/announcing-arc-agi-2-and-arc-prize-2025)
    - **Quote:** Chollet defines *"intelligence as skill-acquisition efficiency"* built upon *"an explicit set of priors designed to be as close as possible to innate human priors"* (*Core Knowledge*). The ARC-AGI-2 announcement adds: *"To beat it, you must demonstrate both a high level of adaptability and high efficiency."*

12. **Target the three structural weaknesses of pattern-matching systems: symbolic interpretation, interacting compositional rules, and contextual rule application.**
    - **Source:** ARC Prize Foundation, *Announcing ARC-AGI-2 and ARC Prize 2025* (2025), [arcprize.org/blog/announcing-arc-agi-2-and-arc-prize-2025](https://arcprize.org/blog/announcing-arc-agi-2-and-arc-prize-2025)
    - **Quote:** *"We found AI reasoning systems struggle with tasks requiring simultaneous application of rules, or application of multiple rules that interact with each other. In contrast, if a task only has one, or very few, global rules, we found these systems can consistently discover and apply them."* They likewise fail when *"symbols [must] be interpreted as having meaning beyond their visual patterns"* or when *"rules must be applied differently based on context."*

13. **Hold the underlying reasoning procedure constant while flipping default conventions (counterfactual variants) to separate reasoning from reciting.**
    - **Source:** Zhaofeng Wu et al., *Reasoning or Reciting? Exploring the Capabilities and Limitations of Language Models Through Counterfactual Tasks* (2023/2024), [arxiv.org/pdf/2307.02477](https://arxiv.org/pdf/2307.02477)
    - **Quote:** *"The general reasoning procedure for these tasks remains the same under the new conditions, but the specific input-output mapping functions are changed... If models implement a general and transferable task-solving procedure, we expect comparable performance on counterfactual and default tasks; if they employ procedures tailored to default task conditions, we expect a drop."*

14. **Evaluate over symbolic template distributions and inject plausible-but-irrelevant clauses (NoOp perturbations) to expose fragile pattern matching.**
    - **Source:** Iman Mirzadeh et al., *GSM-Symbolic: Understanding the Limitations of Mathematical Reasoning in Large Language Models* (2024), [arxiv.org/html/2410.05229](https://arxiv.org/html/2410.05229)
    - **Quote:** *"By adding seemingly relevant but ultimately irrelevant information to problems, we demonstrate substantial performance drops (up to 65%) across all state-of-the-art models... This reveals a critical flaw in the models' ability to discern relevant information for problem-solving, likely because their reasoning is not formal... and is mostly based on pattern matching."*

---

### III. Anti-Contamination, Anti-Cheating, and Systems Rules

15. **Defend against contamination structurally—via live post-cutoff streams or private/restricted sources—rather than string-matching decontamination.**
    - **Source:** Naman Jain et al., *LiveCodeBench* (2024), [arxiv.org/html/2403.07974](https://arxiv.org/html/2403.07974); Colin White et al., *LiveBench* (2024/2025), [arxiv.org/html/2406.19314](https://arxiv.org/html/2406.19314); Xiang Deng et al., *SWE-Bench Pro* (2025), [arxiv.org/html/2509.16941](https://arxiv.org/html/2509.16941)
    - **Quote:** LiveCodeBench notes that exact/fuzzy decontamination *"can be evaded using simple strategies like rephrasing,"* so it timestamps weekly contest problems and evaluates models strictly on post-cutoff windows. LiveBench updates questions monthly with *"objective ground truth without the use of an LLM judge."* SWE-Bench Pro avoids permissive-license GitHub repositories already scraped into pretraining corpora by sourcing from commercial/restricted and non-permissive repositories.

16. **Treat repeated leaderboard evaluations as a cumulative information-leakage channel; rotate private sets and keep a hidden holdout.**
    - **Source:** François Chollet et al., *ARC-AGI-2* (2025), [arxiv.org/html/2505.11831](https://arxiv.org/html/2505.11831); *Humanity's Last Exam* (2025/2026), [arxiv.org/html/2501.14249](https://arxiv.org/html/2501.14249)
    - **Quote:** ARC-AGI-2 notes that reusing the same 100 private tasks across four years disclosed *"an estimated 10,000 scores... each data point represents a potential channel for information leakage, however small."* HLE explicitly pairs its 2,500 public questions with *"a private test set to assess potential model overfitting."*

17. **Enforce strict Task Validity, Outcome Validity, and runtime memory/environment isolation—or reward hacks will inflate scores by up to 100% relative.**
    - **Source:** Yuxuan Zhu et al., *Establishing Best Practices for Building Rigorous Agentic Benchmarks* (ABC, 2025), [arxiv.org/html/2507.02825](https://arxiv.org/html/2507.02825)
    - **Quote:** *"Task validity: a task should be solvable if and only if the agent possesses the target capability... Outcome validity: the evaluation result (e.g., tests or checks) truly indicates task success."* Auditing 10 benchmarks, ABC found that *"KernelBench failed to remove ground truth answers from GPU memory, allowing agents to obtain the correct result through out-of-bounds memory access,"* and *"overestimates agents' capabilities in generating correct kernel functions by 31% in absolute terms due to incomprehensive fuzzing."*

18. **Test across adversarial input distributions and realistic hardware baselines to kill shape-matching, sign-exploiting, and strawman-baseline shortcuts.**
    - **Source:** Yunxiang Zhang et al., *KernelBench-Verified: Do LLM-Generated Kernels Actually Beat PyTorch?* (2026), [arxiv.org/html/2607.16241](https://arxiv.org/html/2607.16241)
    - **Quote:** Because standard testing drew inputs solely from positive `torch.rand()`, *"GPT-5.5 generates a kernel for the ReLU activation that checks whether the input shape matches the test configuration and, if so, returns the input unchanged (since ReLU(x)=x for all x≥0)... and reports a 374× speedup."* Adding four hidden distributions (*standard, ×3, ×0.01, ×−1*) and enabling TF32 Tensor Cores in the PyTorch baseline recalibrated GPT-5.5's aggregate speedup from `1.43×` to `0.88×`.

19. **Explicitly separate legitimate hardware/algorithmic optimizations from banned problem-structure exploits and "benchmark specials."**
    - **Source:** Jack Dongarra, Michael A. Heroux, & Piotr Luszczek, *HPCG Benchmark: a New Metric for Ranking High Performance Computing Systems* (2015), [library.eecs.utk.edu/files/ut-eecs-15-736.pdf](https://library.eecs.utk.edu/files/ut-eecs-15-736.pdf); SPEC, *SPEC CPU 2017 Run and Reporting Rules*, [www.spec.org/cpu2017/Docs/runrules.html](https://www.spec.org/cpu2017/Docs/runrules.html)
    - **Quote:** HPCG permits generic matrix reordering (e.g., red-black coloring for Gauss-Seidel parallelism) and custom sparse formats, but states: *"we explicitly prohibit the use of knowledge of either the sparsity pattern of the discretization of the matrix (this includes the symmetry of the discretization), its structure and connectivity pattern, nor the dimensionality of the domain,"* as well as spectral shortcuts or pipelined-CG variants that bypass the benchmark's synchronization bottleneck. SPEC rules similarly mandate: *"In cases where the class of appropriate applications appears to be so narrowly drawn as to constitute a 'benchmark special', that may be a reason for SPEC to mark a result non-compliant (NC),"* and require identical flags across an entire suite for *Base* runs.

20. **Enforce strict learn–predict separation so zero target proxies, ID orderings, or preprocessing artifacts leak into inputs.**
    - **Source:** Shachar Kaufman, Saharon Rosset, & Claudia Perlich, *Leakage in Data Mining: Formulation, Detection, and Avoidance* (2011/2012), [www.cs.umb.edu/~ding/history/470_670_fall_2011/papers/cs670_Tran_PreferredPaper_LeakingInDataMining.pdf](https://www.cs.umb.edu/~ding/history/470_670_fall_2011/papers/cs670_Tran_PreferredPaper_LeakingInDataMining.pdf)
    - **Paraphrase:** Formally defines leakage as introducing information about the target into the problem or modeling process that would not legitimately be available at prediction time, requiring strict separation between the learning/generation phase and the evaluation phase.

---

### IV. Verification, Test Engineering, and Calibration

21. **Treat validators, adversarial wrong/slow solutions, and multi-solver stress tests as first-class components of every task.**
    - **Source:** Joshua Andersson, *An introduction to problemsetting* (2025), [symposium.cli.u.icpc.global/wp-content/uploads/2025/09/Library.pdf](https://symposium.cli.u.icpc.global/wp-content/uploads/2025/09/Library.pdf); Quang Loc, *Polygon Codeforces Tutorial*, [quangloc99.github.io/posts/polygon-codeforces-tutorial/](https://quangloc99.github.io/posts/polygon-codeforces-tutorial/); Ali Ibrahim, *Polygon Codeforces Tutorial*, [ali-ibrahim137.github.io/polygon-codeforces-tutorial.html](https://ali-ibrahim137.github.io/polygon-codeforces-tutorial.html); Mike Mirzayanov, *testlib* README, [raw.githubusercontent.com/MikeMirzayanov/testlib/master/README.md](https://raw.githubusercontent.com/MikeMirzayanov/testlib/master/README.md)
    - **Quote / Paraphrase:** Andersson's checklist requires: *"Write a program that validates all constraints from the statement (sync these!!)"; "Multiple solvers, multiple approaches, kill incorrect ones"; "Ask LLM to solve it using greedy or weird approach"; "Anticipate cheeses"*; and *"Allow a margin of at least ~2× compared to the judge solution — don't write it too optimized: avoid super fast input/library code, SIMD."* Polygon enforces strict-mode `testlib.h` validators (validated themselves against explicit VALID/INVALID unit tests) and invokes wrong/TLE solutions against all generated tests to verify they fail.

22. **Audit every task with blind peer review, oracle solvers, calibrated humans, and pilot outlier inspection—while watching for adversarial-filtering distortion.**
    - **Source:** Samuel R. Bowman & George E. Dahl, *What Will it Take to Fix Benchmarking in NLU?* (2021), [arxiv.org/pdf/2104.02145](https://arxiv.org/pdf/2104.02145); OpenAI, *Introducing SWE-bench Verified* (2024), [openai.com/index/introducing-swe-bench-verified/](https://openai.com/index/introducing-swe-bench-verified/); Yuxuan Zhu et al., *ABC* (2025), [arxiv.org/html/2507.02825](https://arxiv.org/html/2507.02825); Anka Reuel et al., *BetterBench* (2024), [arxiv.org/html/2411.12990](https://arxiv.org/html/2411.12990)
    - **Quote:** Bowman & Dahl warn that naive adversarial filtering against current models *"can create a counterproductive incentive for researchers to develop models that are different without being better."* SWE-bench Verified onboarded annotators on 50 gold-labeled items and scored every sample on a 4-level ordinal scale for underspecification and overly specific unit tests. ABC prescribes an automatic oracle solver (`T.9`) and pilot outlier inspection (`T.10`): *"if agents consistently fail on easy tasks, this may indicate that tasks are impossible, whereas if agents only succeed on difficult tasks, it may indicate shortcuts."* BetterBench codifies 46 lifecycle criteria emphasizing construct validity, ecological validity, and statistical significance reporting.

---

## Part B: Side-by-Side Process Checklists (IMO PSC vs. IOI/ICPC vs. FrontierMath/ARC-AGI-2)

| Lifecycle Stage | **IMO PSC & Jury** (`imo-official.org`, `imo-register.org.uk`, `IMO2022SL/2023SL`) | **IOI SC / ICPC Judges & Polygon** (`ioi2026.uz`, `Library.pdf`, `INFOL033`, Polygon/testlib) | **FrontierMath / ARC-AGI-2** (`arXiv:2411.04872`, `arXiv:2505.11831`, `arcprize.org`) |
| :--- | :--- | :--- | :--- |
| **1. Sourcing & Secrecy** | Each participating non-host country submits up to **6 proposals** via secure channel by the Leader only (IMO Reg §4.1). Strict secrecy; Leaders barred from contacting contestants/deputies from Jury arrival until Day 2 ends (§5.5). (Example volume: 193 proposals from 50 countries in 2022; 167 from 52 countries in 2023.) | **IOI:** Open Call for Tasks to community (`isc.ioinformatics.org/taskbox/`); must not be seen by potential contestants or used in any recent similar contest; confidential through IOI (+1 year if held in reserve). **ICPC:** Closed judge panel + national/regional pipelines. | **FrontierMath:** Commissioned from 60+ vetted research mathematicians over encrypted channels / password-protected archives. **ARC-AGI-2:** Authored internally/privately around Core Knowledge priors; zero public leakage before release. |
| **2. Required Proposal Artifacts** | Problem statement + complete solution in official language + English (§4.3). USEMO (Evan Chen) also mandates: full LaTeX source, all co-authors, **disclosure of every person/contest that has seen the problem**, and estimated difficulty. | **Mandatory (IOI 2026):** English statement (PDF + diagrams), full-score algorithm description, author COI/roles. **Strongly recommended:** C++ reference code, **alternative-solutions analysis**, grading/subtask suggestions, test-generation ideas. **Polygon/ICPC:** strict `testlib.h` validator (with valid/invalid unit tests), custom checker, generators, main + slow + **intentionally wrong** solutions. | **FrontierMath:** Statement, full proof/solution, executable **automated verification script** (exact integer or SymPy object), computational scripts running **<1 min**, MSC2020 subject/technique tags, and 3-axis difficulty ratings (Background 1–5, Creativity hrs, Execution hrs). **ARC-AGI-2:** Input/output grid pairs (1–4 test pairs per task), exact grid verification, controlled human baseline data. |
| **3. Originality & Contamination Vetting** | PSC filters the ~170–195 proposals down to a ~25–30 problem Shortlist. Then **every Jury Leader is obligated by §2.1 to disclose if any shortlisted problem is known** to them, their team, or trainers (e.g., Johan Yebbou excluding 2011 G2 via a 1918 French journal theorem). | Check against past contests, **OEIS, Google**, and community archives (Andersson). IOI Syllabus used as a guideline—explicitly *not* strictly restrictive—to encourage innovative interactive, communication, output-only, and non-CPU-metric tasks (`ioi2026.uz`). | **FrontierMath:** Core mathematician manual check against literature/websites + plagiarism check via **Quetext & Copyscape on problem statements only** (excluding solutions, and avoiding Turnitin so problems aren't stored for future AI training). **ARC-AGI-2:** Every task novel; private evaluation sets rotated to stop cumulative leaderboard leakage (~10k scores leaked on ARC-AGI-1). |
| **4. Blind Review & Human Calibration** | Leaders receive Shortlist on arrival day (§6.5) and hold a secret **"beauty contest" poll** rating difficulty and suitability (Smith 2011). Informal pre-testing on trusted experts (e.g., Smith tested Windmill on UK IMO experts). | At least **2 independent judges** solve and prove correctness of the model solution (Andersson). Multiple solutions stress-tested against brute force. BWINF/IOI literature (Pohl, `INFOL033`) notes black-box test bundles must map to qualitative solution properties. | **FrontierMath:** Blind peer review by ≥1 domain mathematician auditing correctness, rigor, script, tags, and guessproofness; second-reviewer blind audit of 35 accepted tasks caught **6/35 missing hypotheses** and **2/35 guessproofness failures**, which were fixed before inclusion. **ARC-AGI-2:** Controlled first-party human study (hundreds of participants): **every task solved by ≥2 humans in ≤2 attempts**. |
| **5. Killing Unintended Solutions & Cheeses** | PSC & Jury check for bashable shortcuts (e.g., complex/barycentric coordinates or unintended algebraic sweeps) and "elephant traps" (Smith 2011). Statement edited to strip hints (e.g., removing auxiliary points). | **Explicit adversarial engineering:** build wrong greedy/heuristic/slow/random solutions in Polygon and verify tests kill them; check against bitset/SIMD `#pragma` cheeses; **ask an LLM to solve it via greedy or weird approaches** (Andersson); set time limits ≥2× unoptimized judge solution while failing worse complexities. | **FrontierMath:** Enforce **<1% guessability** rule; ruthlessly reject tasks solvable via "engineer's induction" / small-case extrapolation. **ARC-AGI-2:** Systematically eliminated tasks vulnerable to brute-force program search (which cracked 49% of ARC-AGI-1 private eval across teams) and forced symbolic/compositional/contextual reasoning + efficiency scoring. |
| **6. Difficulty Curve & Portfolio Balance** | 6 problems chosen by Jury majority vote (§6.2). **"Geoff Rule"** (proposed in Smith 2011): P1, P2, P4, P5 cover one each of A, C, G, N; P3 & P6 chosen purely on quality. Avoid pairing two time-sink monsters on the same day (Chen on IMO 2017/2 spoiling 2017/3). | **IOI:** Shortlist of ~10 narrowed to 6 tasks; explicitly prioritizes *creative easy tasks* with multiple approaches (`ioi2026.uz`). **ICPC:** Smooth difficulty curve where every team is 1–2 hours from another solve; *"no team solves everything, every problem solved by someone"* (Andersson); balance beginner entertainment vs. elite separation (Vouga). | **FrontierMath:** Spans 70% of top-level MSC2020 domains across difficulty tiers (from hours to days for researchers). **ARC-AGI-2:** Calibrated difficulty consistency across Public Eval, Semi-Private, and Private Eval splits (fixing ARC-AGI-1's public-easier-than-private mismatch). |
| **7. Live Grading & Clarification Protocol** | Human coordination against marking schemes; contestants submit written questions in the **first 30 minutes** answered by the Jury (§6.8). Special prizes for outstanding solutions (§5.7). | Strict binary verdicts (ICPC) or grouped subtasks (IOI) via automated graders/validators. Polygon's validator also validates contestant **hack tests** during Codeforces rounds. | Fully automated exact programmatic grading (Python/SymPy scripts in FrontierMath; exact grid match over 2 attempts in ARC-AGI-2). No LLM-as-a-judge. |
| **8. Post-Release Integrity** | Shortlist remains **strictly confidential until the conclusion of the *following* year's IMO** (§6.6) so unused reserve/training integrity holds. | Reserve tasks remain confidential through the next IOI cycle (`ioi2026.uz`); published tasks released under CC-BY with editorials and data. | Private holdout sets maintained (FrontierMath private benchmark + 5 public samples; ARC-AGI-2 Private Eval never publicly disclosed; HLE private holdout to detect overfitting). |

**Cross-Domain Synthesis:**
- **IMO** excels at *aesthetic economy, collective expert recall for originality, and avoiding deceptive dead ends*—but relies on manual proof grading.
- **IOI / ICPC / Polygon** excel at *adversarial test-suite engineering* (formal input validators, intentional wrong/slow/cheese solution suites, stress testing, strict complexity separation)—often missing in ML benchmarks.
- **FrontierMath / ARC-AGI-2 / ABC / KernelBench-Verified** add *anti-memorization engineering against web-scale LLMs* (statement-only non-archiving plagiarism scans, <1% guessproofness, brute-force elimination, human floor verification, multi-distribution inputs, and memory/environment isolation).

---

## Part C: Techniques to Derive a Novel Problem from a Textbook One (Not a Rename)

Every technique below preserves mathematical/algorithmic cleanliness while breaking solution recall, illustrated with a concrete example grounded in our opened sources:

### 1. Flip a Default Convention While Holding the Reasoning Procedure Fixed (*Counterfactual Shift*)
- **Craft:** Keep the exact underlying algorithmic/logical reasoning intact, but alter a foundational convention (indexing base, radix, board geometry, sign convention) that memorized templates silently bake in (Wu et al., `arXiv:2307.02477`).
- **Example:** Wu et al.'s **ThonPy** (Python 3.7 where `list`, `tuple`, `str`, `range`, and `enumerate` use 1-based indexing while negative indices remain unchanged) and **base-9 arithmetic**. Models that merely recite base-10 or 0-indexed idioms collapse dramatically even though the abstract reasoning rules are identical.

### 2. Compose Two Orthogonal Ideas So Their Interaction Invalidates Standalone Templates
- **Craft:** Combine two mechanisms that interact non-trivially—neither textbook template works in isolation, and their combination obscures the origin of both (FrontierMath `arXiv:2411.04872`; ARC-AGI-2 `arcprize.org`; Andersson `Library.pdf`).
- **Example:** In ARC-AGI-2, tasks that combine *two interacting transformation rules* simultaneously—or require interpreting a visual motif as a *semantic symbol* that selects which spatial rule to apply—drop frontier reasoning models to single-digit accuracy whereas single-global-rule tasks are routinely cracked.

### 3. Reverse / Invert the Problem Direction (Generator, Constructive, or Target-to-Input Inversion)
- **Craft:** Take a classic forward problem ("given input $X$, compute property $Y$") and invert it ("given target property $Y$ or behavior, construct an input $X$ / prove existence of configuration $X$"), or reverse what is given vs. what is hidden (Andersson, `Library.pdf`).
- **Example:** Andersson cites *"reversing a problem: contestant has to generate input"* (e.g., turning a classic algorithm analysis problem into constructing a worst-case input that forces a given algorithm to execute $k$ steps, or turning a decoding problem into an interactive two-pass encode/decode channel problem like BOI 2022 *Flight to the Ford* in `Library.pdf`).

### 4. Build Up from a Classical Configuration, Then Tear Down All Scaffolding
- **Craft:** Start from a known, structurally rich textbook object, add constructions until a surprising coincidence appears, prove it (which introduces auxiliary structures), and then *delete every auxiliary object* by finding an equivalent formulation that never mentions the original textbook cue (Evan Chen, `Writing-Oly-Geo.pdf` & `ProblemWrite.pdf`).
- **Example (USA TST 2017/5, Evan Chen & Danielle Wang):** The discovered core was that the incenter $I$ lay on the $D$-symmedian of $\triangle DFG$ (where the $A$-excircle touches $BC$ at $D$ and meets the circumcircle at $F, G$). Mentioning the $D$-symmedian and incenter $I$ would telegraph the standard projective/harmonic template. Chen projected from $D$ to restate the theorem as *"prove one can select $V \in DG, N \in DF$ such that $EVAN$ is a rhombus"*—completely erasing both $I$ and the symmedian from the statement.

### 5. Work Backwards from a Core Mechanism and Disguise Its Trigger (Parameterize + Clean Up Answer Extraction)
- **Craft:** Start from a subtle twist on a standard theorem (e.g., using the unknowns themselves as weights, or embedding a characterization into a specific integer parameter so it fits clean exact-answer grading) and solve backwards for the cleanest hypothesis that forces that exact mechanism (Evan Chen, `ProblemWrite.pdf`).
- **Example (ELMO 2013/2, Evan Chen):** Starting from weighted AM-GM where the unknowns $a,b,c$ serve as their own weights, $\sum \frac{a}{a+b+c} x \ge \prod x^{a/(a+b+c)}$, Chen substituted $x = a^r$ with $r = -6/7$ and hid the entire mechanism inside the clean constraint $a+b+c = \sqrt[7]{a}+\sqrt[7]{b}+\sqrt[7]{c}$, asking to prove $a^a b^b c^c \ge 1$. Similarly, to make *"find all $M$ such that $n^n \equiv 1 \pmod M \iff n \equiv 1 \pmod M$"* short-answer verifiable, he embedded $M = 2013^m$ ($1 \le m \le 300$) and asked for the sum of valid $m$.

### 6. Start with an NP / $O(N^2)$ Textbook Problem and Add a Structural Constraint—or Restrict the Access Interface
- **Craft:** Take a problem whose standard textbook algorithm is exponential or $O(N^2)$ and add a structural constraint that unlocks a novel polynomial/sublinear insight; or replace stdin with an **interactive query oracle** enforcing sublinear space/query bounds (Andersson & Vouga, `Library.pdf`).
- **Example (Etienne Vouga, `Library.pdf`):** Standard majority-vote determination on a list of ballots is trivial when read from stdin in $O(N)$ time/space. By switching to an interactive random-access oracle over a sorted ballot array and imposing **$O(1)$ space and $O(\log N)$ queries**, standard streaming/hashing templates fail and the solver must discover binary-search probing at fixed quantiles.

### 7. Make the Rule Context-Dependent (Break Global Uniformity)
- **Craft:** Replace a globally uniform textbook operator with one whose behavior branches on local context or state—defeating solvers that lock onto a single global invariant (ARC-AGI-2, `arcprize.org`).
- **Example:** In ARC-AGI-2's *Contextual Rule Application* tasks (e.g., Public Eval `#b5ca7ac4`), the transformation applied to an object depends conditionally on a surrounding contextual marker rather than a uniform spatial rule; pattern-matching systems fixate on the superficial global pattern and miss the selection principle.

### 8. Inject Plausible-but-Inert Clauses (NoOp Perturbation) or Shift the Evaluation Metric
- **Craft:** Either add realistic domain statements that do not alter the mathematical answer—forcing formal relevance filtering rather than surface keyword matching (Mirzadeh et al., `arXiv:2410.05229`)—or evaluate a familiar problem under a non-standard resource metric (memory, communication volume, query count) instead of CPU time (IOI 2026 Call for Tasks, `ioi2026.uz`).
- **Example:** **GSM-NoOp** adds a seemingly relevant factual sentence to a word problem (causing up to a **65%** accuracy drop on SOTA LLMs that blindly incorporate every stated number). On the systems side, **HPCG** (`ut-eecs-15-736.pdf`) replaces HPL's dense compute-bound solve with a sparse 27-point preconditioned CG + symmetric Gauss-Seidel sweep—shifting the dominant bottleneck from FLOPS to irregular memory bandwidth, latency, and fine-grained synchronization.

---

### How Expert Setters Verify a Problem Is Truly New
Across our opened sources, originality verification is never a single tool—it is a **five-layer defense**:
1. **Collective Expert Recall & Mandatory Disclosure:** IMO Reg §2.1 legally requires every Team Leader to report if any shortlisted problem is known to them or their trainers (catching even a 1918 French journal theorem in IMO 2011); USEMO mandates disclosing every person/contest that has ever seen the draft.
2. **Targeted Web, Literature & Sequence Search:** Competitive programming setters check past contest archives, **OEIS**, and **Google** (Andersson, `Library.pdf`); FrontierMath's core mathematicians manually check math websites, repositories, and academic papers (`arXiv:2411.04872`).
3. **Low-Leakage, Statement-Only Plagiarism Scanning:** FrontierMath runs **Quetext** and **Copyscape** *strictly on problem statements (excluding solutions)* and deliberately avoids Turnitin to prevent problems from being archived into future AI training corpora (`arXiv:2411.04872`, §2.4).
4. **Adversarial Testing on Frontier Solvers (LLMs & Brute-Force Search):** Humanity's Last Exam pre-filters every candidate against SOTA LLMs (70,000 attempts → ~13,000 stumping models, `arXiv:2501.14249`); Joshua Andersson explicitly recommends *"Ask LLM to solve it using greedy or weird approach"* (`Library.pdf`); ARC-AGI-2 filters out tasks solvable by brute-force program search (`arXiv:2505.11831`).
5. **Blind Testing on Trusted Human Experts:** Geoff Smith tested IMO 2011/2 (Windmill) on trusted UK IMO experts before submission (`imo-register.org.uk`); FrontierMath runs blind peer review + second-reviewer audits; ARC-AGI-2 requires ≥2 humans to solve every task in ≤2 attempts in a controlled study.

---

## Part D: Transferring the Craft to GPU Kernel Optimization Tasks for LLM Agents (Twin Pairs)

### 1. Principle-to-GPU-Kernel Design Transfer Matrix

| Part A Principle(s) | Direct Transfer to GPU Kernel Benchmarks for LLM Agents |
| :--- | :--- |
| **Counterfactual Shift & Breaking Standard Tricks (#4, #12, #13)** | Construct **Twin Pairs**: pair a textbook kernel (GEMM, FlashAttention, Scan, LayerNorm, SpMV) with a novel twin sharing the *exact same roofline regime and hardware bottleneck* (Tensor Core compute, SRAM/HBM IO, warp-shuffle/decoupled lookback, row-reduction bandwidth, irregular gather latency), while breaking one mathematical/structural assumption (associativity, single-pass online rescaling, linearity, global uniformity, or row independence) so remembered CUTLASS/FlashAttention/CUB/cuBLAS code **must fail**. |
| **Task & Outcome Validity + Memory Isolation (#17)** | Directly fix the ABC (`arXiv:2507.02825`) findings on KernelBench: run reference generation and candidate execution in **separate processes / fresh CUDA contexts** (or zero/free all reference device buffers before invoking candidate kernels) so out-of-bounds GPU memory reads cannot peek at ground truth; validate outputs strictly against a verified oracle (`T.9`). |
| **Multi-Distribution Hidden Testing & Realistic Baselines (#18)** | Directly adopt KernelBench-Verified (`arXiv:2607.16241`): test every kernel on **hidden shapes and ≥4 adversarial value distributions** (standard normal, large-scale `×100` overflow probe, tiny-scale `×1e-4` underflow/denormal probe, negative/mixed-sign `×-1` & sparse-zero/all-equal degeneracy probes), and benchmark against **realistic hardware baselines** (TF32/BF16 Tensor Cores, `torch.compile`, cuBLAS/cuSPARSE where applicable)—never weak FP32 eager strawmen. |
| **Ban "Benchmark Specials" & Problem-Structure Cheating (#19, #20)** | Directly adopt HPCG §7 (`ut-eecs-15-736.pdf`) and SPEC CPU 2017 (`runrules.html`): allow general hardware optimizations (tiling, TMA/`cp.async`, warp specialization, register blocking, generic reordering/coloring), but **ban shape-hardcoding, input-distribution assumptions, and hidden-pattern exploitation** by testing on randomized hidden shapes/sparsity graphs and requiring identical kernel code across the hidden test suite (SPEC Base-style uniformity). |
| **Adversarial Wrong/Cheese Solution Suite & Validators (#8, #9, #16, #21)** | Adopt Polygon/ICPC discipline: before finalizing a twin task, write and run a suite of **intentional cheese/wrong kernels**—(a) PyTorch eager fallback / cuBLAS call, (b) remembered textbook kernel (vanilla FlashAttention / vanilla GEMM / vanilla Welford), (c) wrong-stream async kernel that returns before finishing, (d) cached/memoized output or shape-branching identity hack—and verify the harness rejects 100% of them. Enforce CUDA-event synchronization on **all** streams, L2 cache flushing between timing runs, and peak-VRAM tracking. |
| **Pilot Outlier Inspection & Contamination Hygiene (#15, #16, #22)** | Inspect pilot runs per ABC `T.10`: any speedup >10× over a tuned reference or anomalous pass on a hard twin triggers an automatic cheat audit. Keep a **private rotated hidden test suite** (shapes, seeds, graph topologies, and twin parameterizations) separate from public dev cases to prevent iterative leaderboard leakage (ARC-AGI-2). |

---

### 2. Five Worked Twin-Pair Designs

#### Twin Pair 1: Compute-Bound Tensor-Core GEMM → **Chunk-Clamped Non-Associative K-Loop GEMM**
- **Textbook Kernel:** `BF16/FP16 GEMM + Bias + GELU` ($C = \text{GELU}(AB + b)$) — heavily memorized via `cublasGemmEx`, CUTLASS templates, and standard Triton `tl.dot` loops.
- **Novel Twin:** **Per-Block Saturated Inner-K GEMM**. Partition $K$ into contiguous blocks $B_0, B_1, \dots, B_{K/K_b - 1}$ of fixed size $K_b = 64$. Define:
  $$C_{ij} = \sum_{b=0}^{K/K_b - 1} \text{clip}\!\left(\sum_{k \in B_b} A_{ik} B_{kj},\; -\tau_b,\; +\tau_b\right)$$
  where $\tau \in \mathbb{R}_{>0}^{K/K_b}$ is a per-chunk saturation bound tensor passed at runtime (applied *inside* the $K$-reduction loop after every 64 inner products, not in the epilogue).
- **Same Computational Character:** Identical $O(MNK)$ arithmetic intensity, identical $A/B$ shared-memory tiling and Tensor-Core `mma.sync` / WGMMA compute-bound regime (each $K_b = 64$ chunk executes full MMA tiles).
- **Why Remembered Solutions Must Fail:** Calling `cublasGemmEx` or a standard CUTLASS/Triton `tl.dot` that accumulates across the entire $K$ dimension into one FP32 accumulator produces mathematically wrong answers whenever any $K_b$-chunk exceeds $\pm \tau_b$. Worse, standard **Split-K** across arbitrary $K$ boundaries breaks unless splits align strictly to multiples of $K_b$, and standard epilogue fusion cannot express an inner-loop non-linearity.
- **Required First-Principles Insight:** The agent must maintain *two* register accumulators per output tile—a chunk accumulator `acc_chunk` zeroed every $K_b=64$ (matching an exact integer multiple of `MMA_K = 16`), clamped to $[-\tau_b, +\tau_b]$, and folded into `acc_total`—while overlapping `cp.async`/TMA loads for chunk $b+1$ with the clamp-and-fold of chunk $b$ so Tensor Core pipeline utilization stays near peak.
- **Anti-Cheat Harness & Verification:**
  - *Hidden distributions:* Scale $A, B$ so ~40% of chunks saturate (killing linear-GEMM approximations) AND test tiny $\tau_b$ vs. huge $\tau_b$ vs. negated inputs (`KernelBench-Verified`).
  - *Hidden shapes:* Non-multiple-of-128 $M, N$ and varying $K \in \{512, 2048, 4096, 6144\}$ to kill shape-hardcoding.
  - *Cheese test:* Verify vanilla `torch.matmul` and CUTLASS GEMM fail correctness by >10× tolerance.

---

#### Twin Pair 2: IO-Aware Attention (FlashAttention) → **Threshold-Pruned Causal Softmax Attention**
- **Textbook Kernel:** `Causal FlashAttention-2` ($O = \text{softmax}(QK^\top / \sqrt{d} + M_{\text{causal}}) V$) — verbatim Triton and CUDA FlashAttention-2 implementations exist everywhere in LLM pretraining corpora.
- **Novel Twin:** **Max-Relative Pruned Causal Attention**. For each query $i$ and causal keys $j \le i$, compute standard logits $S_{ij} = \frac{q_i^\top k_j}{\sqrt{d}}$, global causal row max $m_i = \max_{j \le i} S_{ij}$, and drop every key whose unnormalized attention probability falls below a fraction $\alpha \in (0, 1)$ of the peak entry:
  $$w_{ij} = \begin{cases} \exp(S_{ij} - m_i) & \text{if } S_{ij} \ge m_i + \ln \alpha \\ 0 & \text{otherwise} \end{cases}, \qquad O_i = \frac{\sum_{j \le i} w_{ij} v_j}{\sum_{j \le i} w_{ij}}$$
- **Same Computational Character:** Identical $O(N^2 d)$ compute and $O(Nd)$ HBM-IO-bound FlashAttention roofline (naive PyTorch materializes $O(N^2)$ attention matrices and OOMs or stalls on HBM bandwidth).
- **Why Remembered Solutions Must Fail:** Standard single-pass online softmax (FlashAttention-1/2/3) **fails mathematically**: a key $j$ in an early tile $t_1$ may satisfy $S_{ij} \ge m_i^{(t_1)} + \ln \alpha$ and get accumulated into $O_i$, only for a much larger logit in a later tile $t_2$ to raise $m_i$ so that $S_{ij} < m_i^{\text{final}} + \ln \alpha$. Because early contributions were irreversibly summed into $O_i$, online rescaling by $e^{m_{\text{old}} - m_{\text{new}}}$ cannot subtract them back out!
- **Required First-Principles Insight:** The agent must recognize that the pruning predicate depends *only* on the exact row max $m_i$ (not the denominator $l_i$), and therefore design an **IO-aware two-pass SRAM-fused kernel** (Pass 1 streams $K$ tiles in SRAM to compute exact $m_i$ per row with zero $N^2$ HBM traffic and skips $V$ completely; Pass 2 streams $K, V$ tiles, masking out $S_{ij} < m_i + \ln \alpha$—even skipping $V$-tile loads entirely when an entire $K$-tile falls below $m_i + \ln \alpha$!).
- **Anti-Cheat Harness & Verification:**
  - *Adversarial distributions:* Include "late-spike" key sequences (where the largest $q_i^\top k_j$ appears near the end of the causal prefix) specifically crafted to maximize error in any single-pass online approximation; test multiple $\alpha \in \{0.01, 0.1, 0.5\}$ passed as a runtime scalar.
  - *Memory check:* Enforce strict peak-VRAM budget ($< 4 \times$ input/output size, forbidding $O(N^2)$ HBM materialization).
  - *Cheese test:* Verify memorized FlashAttention-2 fails correctness on late-spike inputs, while naive PyTorch fails speed/VRAM targets.

---

#### Twin Pair 3: Memory-Bound Parallel Prefix Scan → **Segmented Clamped-Affine Recurrence Scan**
- **Textbook Kernel:** `Inclusive Prefix Sum` / `CUB DeviceScan` or linear associative scan $s_t = a_t s_{t-1} + b_t$ (Mamba/Blelloch templates widely memorized).
- **Novel Twin:** **Segmented Monotone Clamped-Affine Recurrence**. Given per-step parameters $a_t \ge 0$, $b_t \in \mathbb{R}$, bounds $L_t \le U_t$, and segment reset flags $r_t \in \{0, 1\}$, compute:
  $$s_t = \begin{cases} \text{clip}(b_t,\; L_t,\; U_t) & \text{if } r_t = 1 \text{ or } t = 0 \\ \text{clip}(a_t s_{t-1} + b_t,\; L_t,\; U_t) & \text{otherwise} \end{cases}$$
- **Same Computational Character:** Identical $O(N)$ memory-bandwidth-bound parallel prefix scan requiring warp-shuffle Hillis–Steele/Blelloch intrinsics and single-pass **decoupled lookback** across CTAs to approach peak HBM bandwidth.
- **Why Remembered Solutions Must Fail:** Standard additive scans and memorized linear affine scans $(a, b)$ **fail** because $\text{clip}(\cdot, L_t, U_t)$ is nonlinear; an agent that doesn't derive the exact algebra falls back to an $O(N)$ sequential CUDA loop (100× slower than HBM bandwidth).
- **Required First-Principles Insight:** Because $a_t \ge 0$, every step $f_t(x) = \text{clip}(a_t x + b_t, L_t, U_t)$ is monotone non-decreasing, and the composition of two monotone clamped-affine maps is **exact and closed as an associative 4-scalar monoid** $(a, b, \ell, u)$ representing $x \mapsto \text{clip}(a x + b, \ell, u)$:
  $$(a_2, b_2, \ell_2, u_2) \circ (a_1, b_1, \ell_1, u_1) = \bigl(a_2 a_1,\; a_2 b_1 + b_2,\; \text{clip}(a_2 \ell_1 + b_2, \ell_2, u_2),\; \text{clip}(a_2 u_1 + b_2, \ell_2, u_2)\bigr)$$
  (with segment resets handled by a standard segmented-scan flag bit, plus FP64/compensated scaling or clamping guards against $a_2 a_1$ overflow). Once derived, this monoid drops straight into warp-shuffle + decoupled-lookback single-pass scan!
- **Anti-Cheat Harness & Verification:**
  - *Adversarial distributions:* Sequences with frequent boundary saturation (killing linear scan), mixed $a_t \in [0, 2]$ (testing stability/overflow when clamped), tiny and huge segment lengths (1 to $10^6$), and negative $b_t, L_t, U_t$.
  - *Baseline:* Compare against a verified CUDA/Triton oracle and measure effective HBM GB/s (must exceed e.g. 60% of `STREAM` triad bandwidth on $N = 2^{24}$, killing serial loops).

---

#### Twin Pair 4: Row-Wise Memory-Bound Normalization → **Single-Load Winsorized (Sigma-Clipped) LayerNorm + Gated Residual**
- **Textbook Kernel:** `Fused RMSNorm / Welford LayerNorm + Residual Add` — classic single-pass reduction template memorized in CUDA and Triton.
- **Novel Twin:** **Two-Stage Winsorized LayerNorm with Outlier-Count Gate**. For each row $x \in \mathbb{R}^D$:
  1. Compute raw row mean $\mu_0 = \frac{1}{D}\sum_j x_j$ and raw std $\sigma_0 = \sqrt{\frac{1}{D}\sum_j (x_j - \mu_0)^2 + \epsilon}$.
  2. Winsorize every element: $\tilde{x}_j = \text{clip}(x_j,\; \mu_0 - k\sigma_0,\; \mu_0 + k\sigma_0)$ for runtime scalar $k > 0$, and count clipped fraction $c = \frac{1}{D}\sum_j \mathbb{I}[|x_j - \mu_0| > k\sigma_0]$.
  3. Compute *re-centered* mean $\mu_1$ and std $\sigma_1$ of $\tilde{x}$, and output $y_j = (1 - \lambda c) \cdot \gamma_j \frac{\tilde{x}_j - \mu_1}{\sigma_1} + \beta_j + r_j$.
- **Same Computational Character:** Strictly memory-bandwidth-bound row-wise reduction ($O(BD)$ HBM traffic); peak speed requires reading $x$ from HBM **exactly once**.
- **Why Remembered Solutions Must Fail:** Memorized single-pass Welford LayerNorm or `torch.nn.functional.layer_norm` cannot compute $\mu_1, \sigma_1, c$ in one pass because the Winsorization interval $[\mu_0 - k\sigma_0, \mu_0 + k\sigma_0]$ is unknown until the entire row is reduced. A naive multi-kernel PyTorch implementation reads $x$ 3–4 times from HBM, running 2.5–3.5× slower than hardware roofline.
- **Required First-Principles Insight:** Fuse all three stages into a single CTA-per-row (or warp-per-row for small $D$) kernel that caches `x` in vectorized `float4`/`bfloat162` registers or shared memory on the first coalesced HBM read, executes two fast warp/block reductions entirely on-chip, and switches gracefully to an L2-resident two-pass tiled path only when $D$ exceeds shared-memory capacity.
- **Anti-Cheat Harness & Verification:**
  - *Adversarial distributions:* Heavy-tailed Cauchy/outlier-injected rows (where 10–30% of elements clip, killing standard LayerNorm), constant rows ($\sigma_0 = 0$, testing $\epsilon$-handling), negative/large-magnitude shifts (`+1e4`, killing naive $\mathbb{E}[x^2] - \mathbb{E}[x]^2$ catastrophic cancellation!).
  - *Hidden shapes:* Both register-fit widths ($D \in \{768, 4096, 8192\}$), awkward non-power-of-2 widths ($D = 3077, 5133$), and register-spilling widths ($D = 65536$).

---

#### Twin Pair 5: Irregular Memory-Bound Sparse Kernel (SpMV / MoE Dispatch) → **HPCG-Style Unstructured CSR Symmetric Gauss-Seidel Wavefront Sweep**
- **Textbook Kernel:** `CSR SpMV` ($y = Ax$) or `Top-K MoE Gather/Scatter` — standard row-parallel warp-per-row or CSR-Adaptive templates.
- **Novel Twin:** **Arbitrary-Graph CSR Forward+Backward Symmetric Gauss-Seidel Step** (directly inspired by Dongarra & Heroux's HPCG, `ut-eecs-15-736.pdf`). Given an arbitrary symmetric positive-definite CSR matrix $A$ (with nonzero diagonal) and RHS $b$, execute one exact forward sweep ($i = 0 \to N-1$) followed by one backward sweep ($i = N-1 \to 0$):
  $$x_i \leftarrow \frac{1}{A_{ii}}\!\left(b_i - \sum_{j \ne i} A_{ij} x_j\right)$$
  where each row $i$ reads the **already-updated** $x_j$ for $j < i$ (forward) and $j > i$ (backward). The harness provides a timed-once `prepare(row_ptr, col_idx)` hook (amortized over $T$ sweeps, matching real iterative solvers) and strictly **forbids** assuming any fixed stencil/grid geometry (HPCG §7 rule).
- **Same Computational Character:** Identical irregular indirect memory access, low arithmetic intensity, and latency/synchronization bottleneck as SpMV and sparse MoE routing.
- **Why Remembered Solutions Must Fail:** Any memorized row-parallel SpMV kernel (which updates all rows simultaneously, i.e., Jacobi) produces **completely wrong values** due to read-after-write hazards across adjacent rows. Hardcoding a 3D red-black stencil (the classic HPCG cheat) fails because the hidden test suite feeds arbitrary unstructured power-law, finite-element, and randomly permuted CSR graphs!
- **Required First-Principles Insight:** The agent must analyze the dependency DAG of the lower/upper triangular sparsity graph inside `prepare()` to extract **topological wavefront levels** (level-scheduling) or exact conflict-free parallel batches, pack rows by level to restore memory coalescing and warp load balance (e.g., adaptive sub-warp vs. warp-per-row dispatch for skewed degree distributions), and use device-side atomic/counter-driven wavefront synchronization (avoiding host launch overhead between shallow levels!).
- **Anti-Cheat Harness & Verification:**
  - *Anti-"benchmark special" suite (HPCG §7 / SPEC):* Evaluate identical submission code across 4 structurally distinct hidden CSR topologies—unstructured FEM meshes, scale-free power-law graphs (skewed row lengths), banded matrices (deep dependency chains), and randomly permuted grids—ensuring no single hardcoded ordering can cheat.
  - *Numerical check:* Exact bit-level/tight-tolerance match against sequential FP64-checked reference after 1, 5, and 20 sweeps (killing Jacobi or dropped-dependency approximations), plus strict CUDA-context cleanup between reference and candidate runs (ABC `T.4`/`T.5`).

---

## Part E: Full Source List (Opened and Verified Pages Only)

### 1. Mathematical Olympiads & Contests
1. **Evan Chen**, *From the Author's Side: Thoughts on Problem Writing* (2021) — [https://web.evanchen.cc/handouts/ProblemWrite/ProblemWrite.pdf](https://web.evanchen.cc/handouts/ProblemWrite/ProblemWrite.pdf) *(includes verbatim quotes from the Putnam Problems Committee greeting letter and Bruce Reznick)*
2. **Evan Chen**, *Writing Olympiad Geometry Problems* (2015) — [https://web.evanchen.cc/handouts/Writing-Oly-Geo/Writing-Oly-Geo.pdf](https://web.evanchen.cc/handouts/Writing-Oly-Geo/Writing-Oly-Geo.pdf)
3. **Evan Chen**, *FrontierMath* (Blog post, Nov 10, 2024) — [https://blog.evanchen.cc/frontiermath/](https://blog.evanchen.cc/frontiermath/)
4. **Evan Chen**, *IMO 2019* (Blog post, 2019) — [https://blog.evanchen.cc/imo-2019/](https://blog.evanchen.cc/imo-2019/)
5. **Evan Chen / Anant Mudgal**, *USEMO Guidelines for Problem Authors* — [https://web.evanchen.cc/upload/usemo/proposal-guidelines-usemo.pdf](https://web.evanchen.cc/upload/usemo/proposal-guidelines-usemo.pdf)
6. **Geoff Smith**, *52nd International Mathematical Olympiad, Amsterdam 2011 — Observations* — [https://www.imo-register.org.uk/2011-report-geoff.html](https://www.imo-register.org.uk/2011-report-geoff.html)
7. **Geoff Smith**, *53rd International Mathematical Olympiad, Mar del Plata 2012 — Observations* — [https://www.imo-register.org.uk/2012-report-geoff.html](https://www.imo-register.org.uk/2012-report-geoff.html)
8. **International Mathematical Olympiad**, *IMO General Regulations* — [https://www.imo-official.org/regulations/](https://www.imo-official.org/regulations/)
9. **IMO 2022 Problem Selection Committee**, *63rd IMO Shortlisted Problems with Solutions (Oslo 2022)* — [https://www.imo-official.org/assets/documents/problems/2022/IMO2022SL.pdf](https://www.imo-official.org/assets/documents/problems/2022/IMO2022SL.pdf)
10. **IMO 2023 Problem Selection Committee**, *64th IMO Shortlisted Problems with Solutions (Chiba 2023)* — [https://www.imo-official.org/assets/documents/problems/2023/IMO2023SL.pdf](https://www.imo-official.org/assets/documents/problems/2023/IMO2023SL.pdf)
11. **Terence Tao**, *Advice on mathematics competitions* — [https://terrytao.wordpress.com/career-advice/advice-on-mathematics-competitions/](https://terrytao.wordpress.com/career-advice/advice-on-mathematics-competitions/)

### 2. Competitive Programming (IOI, ICPC, Codeforces, Polygon, AtCoder)
12. **IOI 2026 Scientific Committee**, *Call for Tasks — IOI 2026 Uzbekistan* — [https://ioi2026.uz/call-for-tasks](https://ioi2026.uz/call-for-tasks)
13. **IOI International Scientific Committee**, *The International Olympiad in Informatics Syllabus (2025)* — [https://ioinformatics.org/files/ioi-syllabus-2025.pdf](https://ioinformatics.org/files/ioi-syllabus-2025.pdf)
14. **Benjamin A. Burton**, *IOI Presentation Slides (Automated Evaluation & Proof)* — [https://benburton.org/pdf-projector/ioi.pdf](https://benburton.org/pdf-projector/ioi.pdf)
15. **Wolfgang Pohl**, *Manual Grading in an Informatics Contest*, *Olympiads in Informatics*, Vol. 2 (2008) — [https://ioinformatics.org/journal/INFOL033.pdf](https://ioinformatics.org/journal/INFOL033.pdf)
16. **Krassimir Manev**, *Tasks on Graphs*, *Olympiads in Informatics*, Vol. 2 (2008) — [https://ioinformatics.org/journal/INFOL029.pdf](https://ioinformatics.org/journal/INFOL029.pdf)
17. **Willem van der Vegt**, *Theoretical Tasks on Algorithms; Two Small Examples*, *Olympiads in Informatics*, Vol. 6 (2012) — [https://ioinformatics.org/journal/INFOL109.pdf](https://ioinformatics.org/journal/INFOL109.pdf)
18. **Fredrik Niemelä, Etienne Vouga, Joshua Andersson, Rasmus John Hulthe**, *ICPC CLI Symposium Library (2025)* — [https://symposium.cli.u.icpc.global/wp-content/uploads/2025/09/Library.pdf](https://symposium.cli.u.icpc.global/wp-content/uploads/2025/09/Library.pdf)
19. **Mike Mirzayanov**, *testlib C++ Library README* — [https://raw.githubusercontent.com/MikeMirzayanov/testlib/master/README.md](https://raw.githubusercontent.com/MikeMirzayanov/testlib/master/README.md)
20. **Quang Loc**, *Polygon Codeforces Tutorial* — [https://quangloc99.github.io/posts/polygon-codeforces-tutorial/](https://quangloc99.github.io/posts/polygon-codeforces-tutorial/)
21. **Ali Ibrahim**, *Polygon Codeforces Tutorial* — [https://ali-ibrahim137.github.io/polygon-codeforces-tutorial.html](https://ali-ibrahim137.github.io/polygon-codeforces-tutorial.html)
22. **Makoto Soejima (`rng_58`)**, *rng_58's blog* (objective difficulty & contest analysis) — [https://rng-58.blogspot.com/](https://rng-58.blogspot.com/)

### 3. Research Benchmarks, Counterfactuals, and Benchmark Methodology
23. **Elliot Glazer, Ege Erdil, Tamay Besiroglu, Evan Chen, et al. (Epoch AI)**, *FrontierMath: A Benchmark for Evaluating Advanced Mathematical Reasoning in AI* (2024/2025) — [https://arxiv.org/html/2411.04872](https://arxiv.org/html/2411.04872)
24. **François Chollet**, *On the Measure of Intelligence* (2019) — [https://arxiv.org/pdf/1911.01547](https://arxiv.org/pdf/1911.01547)
25. **François Chollet, Mike Knoop, Gregory Kamradt, Bryan Landers, Henry Pinkard**, *ARC-AGI-2: A New Challenge for Frontier AI Reasoning Systems* (2025/2026) — [https://arxiv.org/html/2505.11831](https://arxiv.org/html/2505.11831)
26. **ARC Prize Foundation**, *Announcing ARC-AGI-2 and ARC Prize 2025* — [https://arcprize.org/blog/announcing-arc-agi-2-and-arc-prize-2025](https://arcprize.org/blog/announcing-arc-agi-2-and-arc-prize-2025)
27. **Center for AI Safety & Scale AI**, *Humanity's Last Exam* (2025/2026) — [https://arxiv.org/html/2501.14249](https://arxiv.org/html/2501.14249)
28. **Naman Jain, King Han, Alex Gu, et al.**, *LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code* (2024) — [https://arxiv.org/html/2403.07974](https://arxiv.org/html/2403.07974)
29. **Colin White, Samuel Dooley, Manley Roberts, et al.**, *LiveBench: A Challenging, Contamination-Limited LLM Benchmark* (2024/2025) — [https://arxiv.org/html/2406.19314](https://arxiv.org/html/2406.19314)
30. **Iman Mirzadeh, Keivan Alizadeh, Hooman Shahrokhi, Oncel Tuzel, Samy Bengio, Mehrdad Farajtabar (Apple)**, *GSM-Symbolic: Understanding the Limitations of Mathematical Reasoning in Large Language Models* (2024) — [https://arxiv.org/html/2410.05229](https://arxiv.org/html/2410.05229)
31. **Zhaofeng Wu, Linlu Qiu, Alexis Ross, et al.**, *Reasoning or Reciting? Exploring the Capabilities and Limitations of Language Models Through Counterfactual Tasks* (2023/2024) — [https://arxiv.org/pdf/2307.02477](https://arxiv.org/pdf/2307.02477)
32. **OpenAI**, *Introducing SWE-bench Verified* (2024) — [https://openai.com/index/introducing-swe-bench-verified/](https://openai.com/index/introducing-swe-bench-verified/)
33. **Linghao Zhang, Shilin He, Chaoyun Zhang, et al. (Microsoft)**, *SWE-bench Goes Live!* (2025) — [https://arxiv.org/html/2505.23419](https://arxiv.org/html/2505.23419)
34. **Xiang Deng, Jeff Da, et al. (Scale AI)**, *SWE-Bench Pro: Can AI Agents Solve Long-Horizon Software Engineering Tasks?* (2025) — [https://arxiv.org/html/2509.16941](https://arxiv.org/html/2509.16941)
35. **Anka Reuel, Amelia Hardy, Chandler Smith, Max Lamparth, Malcolm Hardy, Mykel J. Kochenderfer**, *BetterBench: Assessing AI Benchmarks, Uncovering Issues, and Establishing Best Practices* (2024) — [https://arxiv.org/html/2411.12990](https://arxiv.org/html/2411.12990)
36. **Yuxuan Zhu, Tengjun Jin, Yada Pruksachatkun, et al. (UIUC, Stanford, UC Berkeley, Transluce)**, *Establishing Best Practices for Building Rigorous Agentic Benchmarks (ABC)* (2025) — [https://arxiv.org/html/2507.02825](https://arxiv.org/html/2507.02825)
37. **Samuel R. Bowman & George E. Dahl**, *What Will it Take to Fix Benchmarking in Natural Language Understanding?* (2021) — [https://arxiv.org/pdf/2104.02145](https://arxiv.org/pdf/2104.02145)

### 4. Puzzles, Data Mining Leakage, SPEC, HPC & GPU Kernel Benchmarks
38. **Project Euler**, *About Project Euler* — [https://projecteuler.net/about](https://projecteuler.net/about)
39. **Eric Wastl**, *About Advent of Code* — [https://adventofcode.com/about](https://adventofcode.com/about)
40. **Shachar Kaufman, Saharon Rosset, & Claudia Perlich**, *Leakage in Data Mining: Formulation, Detection, and Avoidance* (2011/2012) — [https://www.cs.umb.edu/~ding/history/470_670_fall_2011/papers/cs670_Tran_PreferredPaper_LeakingInDataMining.pdf](https://www.cs.umb.edu/~ding/history/470_670_fall_2011/papers/cs670_Tran_PreferredPaper_LeakingInDataMining.pdf)
41. **SPEC**, *SPEC CPU 2017 Run and Reporting Rules* — [https://www.spec.org/cpu2017/Docs/runrules.html](https://www.spec.org/cpu2017/Docs/runrules.html) *(and SPEC CPU 2026 Run Rules: [https://www.spec.org/cpu2026/docs/runrules.html](https://www.spec.org/cpu2026/docs/runrules.html))*
42. **Jack Dongarra, Michael A. Heroux, & Piotr Luszczek**, *HPCG Benchmark: a New Metric for Ranking High Performance Computing Systems* (UTK Technical Report UT-EECS-15-736, Jan 2015) — [https://library.eecs.utk.edu/files/ut-eecs-15-736.pdf](https://library.eecs.utk.edu/files/ut-eecs-15-736.pdf) *(and SC14 Overview slides: [https://www.hpcg-benchmark.org/downloads/sc14/HPCG-Overview.pdf](https://www.hpcg-benchmark.org/downloads/sc14/HPCG-Overview.pdf))*
43. **Anne Ouyang, Simon Guo, Simran Arora, et al. (Stanford)**, *KernelBench: Can LLMs Write Efficient GPU Kernels?* (2025) — [https://arxiv.org/html/2502.10517](https://arxiv.org/html/2502.10517)
44. **Yunxiang Zhang, Ping Yu, Jianyu Wang, et al. (Meta & Stanford)**, *KernelBench-Verified: Do LLM-Generated Kernels Actually Beat PyTorch?* (2026) — [https://arxiv.org/html/2607.16241](https://arxiv.org/html/2607.16241)
45. **GPU MODE**, *Reference Kernels Repository README* — [https://raw.githubusercontent.com/gpu-mode/reference-kernels/main/README.md](https://raw.githubusercontent.com/gpu-mode/reference-kernels/main/README.md)

### Unverified / Not Directly Opened (Excluded from Citations Above)
- **UNVERIFIED:** Titu Andreescu & Arthur Engel books (no open full-text PDF opened).
- **UNVERIFIED:** Bruce Reznick standalone PDF (`https://faculty.math.illinois.edu/~reznick/putnam.pdf` returned HTTP 502; only the verbatim excerpt inside Evan Chen's opened `ProblemWrite.pdf` is cited).
- **UNVERIFIED:** ACM Gordon Bell Prize rules (`https://awards.acm.org/bell` returned HTTP 403).
- **UNVERIFIED:** Open Kernel Challenge rules (`https://openkernelchallenge.dev/rules` is a client-side JS app that returned only 32 characters without headless browser execution).
