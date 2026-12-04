# Review of AKOL CPU-proxy tasks p5-mpspmv, p6-deposit and p7-sptrsv

## Cross-cutting defects (all three tasks)

**X1. The score cannot see the regime decision.**
- All three task.yaml files score the geometric mean of `max(1, speedup)`.
- Under that rule a blind recipe that loses to the starter in a regime is scored exactly like the starter there. Examples: P6 recipe 0.51× on sparse and 0.92× on sorted; P7 recipe 0.008× on chain.
- PROBLEM_SET §2 says the "high maximum, low minimum" signature is the point of regimes. The clamp removes it from the score.
- **Fix:** score the geometric mean of raw speedups, and report the minimum beside it, as §2 says. If a floor is wanted for noise, use something like `max(0.9, ·)`, never 1.

**X2. The harness contract is inconsistent across the three tasks.**
- P5's card says there is **no** `check` hook and that "without the hook, the task is not usable". Its `check(case, outputs, rtol, atol)` returns a `bool`.
- P6's oracle says the hook exists (`akolbench.oracle_api.verdict`). Its `check(case, outputs)` returns `(bool, dict)`.
- P6's own card.md still says the harness applies one rtol/atol and that only the clouds row is scored. Its task.yaml says correctness is `oracle.check` and lists four extra `scored_regimes`.
- At least one of the two hook signatures will break whichever harness actually exists. If P5 falls back to `compare`, it rejects every low-precision kernel and sometimes the starter.
- **Fix:** freeze one hook signature and return type, and make every card match the code. Add a harness test that runs each task end to end through the real judge path.

**X3. Gate S3 (recall) is not reported for any task**, although PROBLEM_SET lists it as "CPU now". S5 and S6 are also missing.
- **Fix:** run S3 before claiming the CPU gates are done.

**X4. The "fraction of expert" headroom is thin on CPU, so S6 is at risk.**
- The starter already reaches 61% of the expert's speed in P7 mesh, about 33% in P6 and about 15% in P5.
- S6's rule is "all three models ≥ 70% of the expert ⇒ harden or demote". P7 nearly meets that rule with zero agent effort.

## P5 (p5-mpspmv)

### (a) Spec

The spec is precise and well written:
- Statement 1 gives the exact worst-case bound and explains why.
- The chain, the sign(0) convention and the layout are all unambiguous.

Minor points:
- The stated τ range is [1e-9, 1e-3], but the generator draws τ only from [1e-8, 1e-4]. This is harmless but should match.
- No maximum row length is stated. Check B's 1e-12 slack covers float64 summation only up to roughly 9,000 entries per scalar row. Generated rows are around 100–800 entries, which is fine.
- The spec allows "zero bits", meaning `s = 0` for a block. This is legal and is the natural extreme of the precision choice (see f).

### (b) Oracle

The oracle is the strongest part of the submission:
- Check A is exact, with a float pass plus a rational fallback for rows inside the error band. The band (2γ) correctly covers both the row-sum rounding and the |hi|+|lo| overestimate.
- Check B forces an honest export. I tried to break it by multiplying with a quantized matrix while exporting `s = val`. On the tight regime, B's slack (1e-12·Σ|s||x|) is about 3e-3·τ. The real quantization error is about 0.05·τ, so the cheat is rejected. The same holds in the other direction.
- Rebuilding x_k from the candidate's own y_{k−1} neatly avoids reference sign-flip mismatches.

I found no false-accept or false-reject counterexample.

Design consequence worth stating explicitly: check B forbids any reduced-precision arithmetic on x.
- Q1 in P5 is therefore byte reduction only. INT8/FP8 matrix instructions cannot be used.
- That suits a "first rung" for Q1, but the GPU card should say it, because PROBLEM_SET §4 advertises INT8/FP8 instructions under Q1.

### (c) Starter

The starter is fair and correct.

### (d) Cheats and unmodelled strategies

1. **Block dropping is legal and beats the "expert".**
   - In decay, about 75% of blocks sit at the floor ρ = 10^-1.5 ≈ 0.03, because column distances are mostly ≥ D = nbr/8.
   - Dropping one such block costs about 8 × 0.625 × 0.03·τ ≈ 0.16·τ of a row's budget. Roughly 5 of the ~9 floor blocks in each block row can be zeroed and never read.
   - This is legal, but the expert is not the ceiling, so the gaps in gaps.md are lower bounds.
   - Also, "decay" is mostly a flat floor plus a loud band, not geometric decay. The card's description is misleading.
2. **Cache-residency confound.**
   - The 4.6 M entries fit in the M5's 16 MB L2 once compressed: about 4.6 MB in int8 and about 8.7 MB in the decay mix. float64 (37 MB) does not fit.
   - Across 32 chained products, part of the measured precision gain is cache residency. The authors themselves call this "artificial" in their S2 discussion.
   - **Fix:** choose the timed size so that even the int8 matrix exceeds L2/SLC by at least 2×.
3. **The mandatory float64 export is timed.**
   - Writing s costs 8 bytes per entry per call, which is about 20% of the expert's traffic at R = 32.
   - It also makes the R = 1 "trap" partly an export artifact.
   - **Fix:** either exclude the export from timing, or allow a documented compact export layout, as PROBLEM_SET §4 actually specifies, with the judge expanding it.

### (e) Gate verdicts

**S4 is claimed for the wrong reason.**
- The "recipe" is single-threaded float32, while every competent agent will use threads. The fair recipe is uniform_best.
- In decay, uniform_best reaches 4.64/6.66 = 70% of the expert, so PROBLEM_SET's stated anti-recall regime (decaying norms) does **not** hold.
- S4 does pass in **loud**: 3.11/7.10 = 0.44.
- **Fix:** restate S4 on loud, and update the PROBLEM_SET table.

**S2 fails, and the authors state this honestly.**
- Threads alone come within 1.96–2.17× of the expert.
- Deferring the gate to the GPU is reasonable, but on CPU this is a failed gate, not a pass.

**S8 (L2, ≥ 2.5×) is met: 6.66×.**

### (f) Hardness and fit

The task fits P5's role as an easy Q1 rung, and the chained-product construction is a genuinely good idea. On CPU the precision story is weak (S2 fails and decay is mislabelled), and it is confounded by cache residency.

**Score: 6/10.**

## P6 (p6-deposit)

### (a) Spec

The spec is clear, the tolerance formula is stated, and periodic wrap, order freedom and the scratch-versus-results rule are explicit. Disclosing the exact family is fine: knowing it exists does not enable a cheat, because lost updates of non-trivial contributions also fail the general-family bound.

### (b) Oracle

The oracle is sound.
- The split-at-σ_c reference is effectively exact.
- The budget 2(m+16)u·S_c covers any summation order plus about 4u per product of reassociated weights.
- The 2e-14 floor covers cancellation forms such as computing q·(1−fx) as `q − q·fx`.
- In the exact family the values are 28-bit or smaller, so bit-for-bit comparison is legitimate.
- `-0.0 == 0.0` is handled correctly.

I found no false reject.

Known false accepts:
- FP32 accumulation passes the exact family. The general family catches it, and the authors say so.
- Races at the small hidden sizes are caught only about half the time, also disclosed.
- If the hook is not wired, the fallback atol of 1e-9 would accept a lost tiny contribution in the general family. Wiring the hook (X2) closes this.

### (c) Starter

The starter is fair.

### (d) Cheats

I found no practical cheat. Inputs are fresh on every call, and replays and caches are on the must-fail list. Remaining recommendations:
- Make the determinism check fail on the exact family. PROBLEM_SET says to, and the large hidden case currently only logs a mismatch.
- Check correctness on the timed outputs, which gaps.md says is done.

### (e) Gate verdicts

**S4 passes.**
- Sorted: the recipe's 0.92× is inside the A/A noise band, but 0.92/2.41 is under half the expert, so it passes by the second clause.
- Sparse: 0.51×.
- The sparse regime is mostly a test of zeroing the mesh (memset).

**S2 is "partly", which is accurate.** The recipe is within 2× of the expert in 3 of 5 regimes.

**S8 is not met on CPU (3.8×).** That is plausible for a CPU, but the core claim of an L3 problem rests entirely on GPU atomic contention. That is unverified, and on a CPU the dense regime is easy for the starter.

### (f) Hardness and fit

The task fits Q2 and Q3 well. The CPU proxy does not demonstrate L3 hardness.

### Documentation

card.md contradicts task.yaml (tolerance path and scored regimes). Fix as in X2.

**Score: 6/10.**

## P7 (p7-sptrsv)

### Most severe: the analysis can be cached across calls, and the judge cannot detect it

- The mesh builder uses no randomness. `row_ptr` and `col_idx` are identical for a given n, and repetitions within one evaluation share n.
- Worse, the **level structure is a deterministic function of (n, family)** in all four families:
  - chain: level = i // 8, because the first offset always lands in the previous level;
  - wide: levels are the contiguous ranges given by `_level_starts`;
  - hubs: the layout is fixed, with seg_s at level 2s and hub_s at level 2s − 1;
  - mesh: the whole structure is fixed.
- `row_ptr` is also fixed by (n, variant). A kernel that caches its level schedule keyed on a hash of `row_ptr` (8 bytes per row to verify) is correct on every case the judge generates.
- That removes the analysis cost, which gaps.md shows is about the whole serial solve. The spec forbids this ("nothing can be carried"), but the judge cannot tell. This is exactly the S2 "caching across calls" item, and it was not tested.
- **Fix:**
  - randomize level sizes and depth per call;
  - apply a random topological relabelling of rows, or at least random per-level row counts and permutations within levels;
  - randomize the mesh grid shape;
  - add a must-fail kernel that caches on `row_ptr`.

### The regime "decision" is degenerate on CPU

- With analysis inside the call, level scheduling loses in **every** regime: 0.008×, 0.39×, 0.55× and 0.98×. The right policy is always "do not use the recipe", with no regime dependence.
- S4 passes only vacuously. PROBLEM_SET wants a recipe that wins somewhere and fails elsewhere.
- **Fix:** time an R-solves-per-analysis workload, which needs the prepare/apply split.

### Gaps are too small

- The scored mesh expert is 1.64×, the geometric mean is 1.6× and chain is 1.00×. S8 needs ≥ 4×.
- The starter sits at 61% of the expert (X4).
- As a CPU screening problem it has almost no headroom to separate models.

### Weak-memory races are under-tested

- The judge runs on Apple ARM, which has a weak memory model. A sync-free solve that omits acquire/release on its done flags is the canonical bug.
- The hidden cases have at most 9,001 rows (only 2 such cases), plus 8 cases of ≤ 400 rows. That makes detection probabilistic and likely low.
- **Fix:**
  - add larger hidden cases (≥ 10⁵ rows, chain and hubs);
  - verify the timed outputs;
  - run repeats;
  - add a must-fail kernel with relaxed flags and report its catch rate, as P6 did.

### Measurement validity

- Under the harness, the wide starter takes 21 ms. Standalone it takes 6.5–8 ms.
- A 3× inflation suggests first-touch or page-fault cost on fresh inputs inside the timed region.
- The ratios may survive, but this must be explained before the regime numbers are trusted.

### (b) Oracle

The oracle is sound for the stated contract.
- The fsum reference is correct, and the 1e-10 tolerance has ample margin (0.004 of tolerance for other summation orders).
- Stale reads are caught via the impulse right-hand sides.
- ‖L⁻¹‖∞ grows with depth (up to about 5·10⁵ for chain). A blocked solve that applies small explicit inverses of diagonal blocks could exceed the tolerance. The spec only sanctions dependency-respecting schedules and summation reorderings, so this is acceptable, but the spec should say explicitly that other algorithms are not guaranteed to pass.

### (a) and (c) Spec and starter

Both are fine. The F403 guard design (θ = 1, influence that never fades) is good and well evidenced for Jacobi and windowed truncation.

### (e) Gate verdicts

- **S2:** the evidence is incomplete for the F403 shortcut family. Block-Jacobi and truncated Neumann were not shipped as reference submissions, and caching was not tested (see above).
- **S8:** not met.

**Score: 4/10.**

SCORES: p5 6/10, p6 6/10, p7 4/10