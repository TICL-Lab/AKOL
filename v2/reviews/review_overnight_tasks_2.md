# Review of AKOL CPU-proxy tasks p5-mpspmv, p6-deposit and p7-sptrsv (round 2)

I checked the three tasks against PROBLEM_SET.md and the first review. Where I make a quantitative claim, I give the arithmetic so it can be checked.

## Cross-cutting

**C1. Output-buffer state is not specified, and it can be exploited (P6 especially).**
- P7's oracle says the harness writes every timed repetition into the buffers made for the first one.
- If the harness does not poison outputs before each call, a P6 kernel can do the following:
  - keep as "scratch" the list of cells it touched last call;
  - re-zero only those cells instead of the whole mesh.
- In the `sparse` regime (160³ mesh = 33 MB to zero, 32k particles, about 262k touched cells) this is a 10× or larger cheat. That regime is one of five in the score.
- The spec permits scratch to be kept, so the cheat is in a grey zone, and no must-fail kernel covers it.
- **Fix:**
  - fill every output buffer with NaN or random bits before every call, including timed repetitions;
  - state in all specs that output contents on entry are unspecified;
  - add a must-fail "dirty-list zeroing" kernel.

**C2. S3 (recall), S5 and S6 are still not run.** PROBLEM_SET lists all three as "CPU now". No task has passed its CPU screening as defined; only S1, S2, S4 and S8 have evidence.

**C3. No A/A noise band is reported for P5 or P7.**
- The machine was swapping, and single starter samples vary 2–3×: P5 73–184 ms, P7 11–35 ms.
- The decisive ratios are inside the plausible noise band:
  - P5: expert/shortcut 1.22–1.38;
  - P7: mesh 1.22×.
- P6 did report A/A (0.93–1.03).
- **Fix:** add a 30-repetition A/A row for P5 and P7 (task.yaml already defines `aa: 30`), and rerun on a quiet machine.

**C4. Judge memory may be causing the swap the authors blame on other jobs.**
- P5's `diagnose` at the timed size builds about 7 int64 arrays of 36.9 M entries (`rows`, `within`, `blk`, `order`, `cols`, …), about 2 GB, plus per-product temporaries. It does this on every timed repetition.
- P7's reference is a pure-Python fsum loop over about 2 M rows per repetition.
- **Fix:** run the check outside the measured window and lower its memory footprint (block-wise expansion), then re-measure.

## P5 (p5-mpspmv)

### Defects, most severe first

1. **S4 fails; it is not "marginal".**
   - PROBLEM_SET §2 says the recipe must lose to the starter, or reach *under half* the expert's speedup, in some regime.
   - The 0.70 line used by the first review and by the authors is S6's threshold, not S4's.
   - uniform_best reaches 3.22/4.81 = 0.67 in decay and 0.66 in loud. Measured as gap fraction instead, (3.22−1)/(4.81−1) = 0.58. Both are above 0.5.
   - The only regime where a "recipe" loses is the single-threaded float32 strawman, which the authors themselves disown.
   - The PROBLEM_SET P5 row ("decaying norms: it reaches under half the expert") is not supported on CPU.

2. **S2 fails, and S8 is met without any Q1 content.**
   - Threads alone reach 3.83× (S8 needs ≥ 2.5×) and sit within 1.22–1.38× of the expert, which is inside the unmeasured noise (C3).
   - On this CPU the task currently measures threading, not precision choice.
   - The authors' own arithmetic gives a cheap fix:
     - preparation costs one pass, about 10 ms in the expert and about 2.7 ms ideally;
     - each compressed product costs about 1 ms, against 2.7 ms for the shortcut.
   - **Fix:** raise R to 32–64 at the same matrix size; the starter becomes about 0.35–0.7 s, still under `baseline_seconds: 2.0`. Expected effect:
     - expert ≈ 10 + 32 × 1 = 42 ms, against shortcut ≈ 86 ms at R = 32, so ≥ 2×;
     - this also widens the gap between uniform_best and the expert.
   - Keep the R = 1 workload as the "do not prepare" control, and **score** it. It is the only regime where the decision flips.

3. **Spec/oracle mismatch on the ignored scale.**
   - The spec says the scale "is ignored" for codes 0, 3 and 4.
   - `expand` rejects any non-finite `fmt` entry, so `fmt = [4, NaN]` fails. This is a concrete false reject of a spec-legal output.
   - **Fix:** either require finite scales in the spec, or mask the scale before the finiteness test.

4. **Spec layout ambiguity.**
   - The spec says `fmt` is "two float64 per stored block" (flat).
   - The oracle requires shape `(nblocks, 2)`.
   - This is probably harmless if the harness reshapes, but it should be stated.

5. **Minor.**
   - There is no stated maximum row length. Check B's 1e-12 slack fails honest float64 sums beyond roughly 9k entries per scalar row. That is safe at the generated sizes, but the spec should cap it.
   - The tight regime adds nothing beyond "threads" (expert/shortcut 0.85×). It is a valid control, but it weighs 1/4 of the score.

### Assessment

- **Oracle:** excellent. The exact checks A/B/C, the rational fallback and the honest-export enforcement all hold. I found no false accept.
- **Starter:** fair.
- **Earlier fixes:** decay is now genuinely geometric, the export is compact, and the residency confound was removed honestly.
- **Remaining problem:** the CPU proxy currently fails both anti-recall gates (S2, S4). A parameter change, R, probably fixes both.

## P6 (p6-deposit)

### Defects, most severe first

1. **C1, dirty-list zeroing** (above). The sparse regime is memset-dominated, so this is where an output-state exploit pays most.

2. **The spec overstates "a missed or duplicated addition always fails".** It is true only in the exact family.
   - Counterexample in the general family: in a dense cell with m ≈ 10⁴ and S_c ≈ 10³, the budget is ≈ 10⁴ · 2.2e-16 · 10³ ≈ 2e-9.
   - A dropped contribution from a particle with fx, fy, fz ≈ 0.999 is about q · 10⁻⁹ < 2e-9. It passes.
   - In the exact family, zero-weight corners (fx = 0) can be skipped undetectably, which is fine.
   - **Fix:** reword to "in the exact family, any missed or duplicated addition fails".

3. **The tolerance rejects a natural legal-looking optimisation, and the spec does not say so.**
   - The optimisation: accumulate per-base-cell moments (Σq, Σq·fx, …, Σq·fx·fy·fz), then expand the eight corners.
   - Its error scales with Σ|q| of the cell, not with S_c of the contributions. In dense cells it exceeds the per-cell bound.
   - The spec defines contributions as `q·wx·wy·wz`, so this is defensible.
   - **Fix:** say explicitly that only reordering of additions (and of the four-factor product) is guaranteed.

4. **The S4 evidence is thinner than claimed.**
   - Sorted 0.92× lies inside the A/A band (0.93–1.03), so "loses to the starter" is not shown. It passes only via the second clause: 0.92/2.41 < 0.5.
   - Sparse 0.51× is solid, but the decision it tests is "parallel memset, no sort", which is shallow.
   - The verdict stands, but the wording should change.

5. **S8 is not met (3.8×), and the L3 claim is entirely a GPU atomic-contention claim.** This is acceptable for a CPU screen if it is labelled as such, and it is.

6. **Stale documentation.**
   - The `card_check` docstring still says "not yet called by the harness".
   - `pair: p6-deposit # no twin` conflicts with P5's `pair: none`.
   - The determinism-as-failure check applies only when the last large case happens to be exact-family (about 50% of draws). It is worth forcing one large exact case per evaluation.

### Assessment

- **Oracle:** sound, with no false reject found. The split-sum reference and the exact family are well done, and the race catch rate is measured honestly (20/20 evaluations).
- **Spec:** clear.
- **Starter:** fair.
- **Fit:** good for Q2 and Q3. Its L3 status awaits the GPU.
- **To reach acceptance:** fix C1 and the spec wording.

## P7 (p7-sptrsv)

### Defects, most severe first

1. **The task violates PROBLEM_SET §4.1 by construction, and S4 is vacuous.**
   - §4.1 mandates separate `prepare` and `apply` wherever preprocessing exists, with R = 1 and R = 10–100 reported. Level analysis is exactly such preprocessing.
   - Without the split, level scheduling loses in every regime (0.02–0.57×). The "regime decision" is the constant "never analyse".
   - The authors correctly call S4 vacuous. A vacuous pass is not a pass of the gate's intent ("fast in one regime, slower than the starter in another").
   - **Fix:** this is a harness prerequisite, not a task tweak. Until the split exists, P7 should be reported as **S4 not established**.
   - Their own estimate says apply-only level scheduling would win in wide and hubs (about 1.9× and 1.5×) and lose in chain and mesh. That is exactly the wanted signature.

2. **The timed regime has almost no headroom, and part of the headroom elsewhere is a generator artifact.**
   - On mesh the expert gets 1.22×, so the starter is at 0.82 of the expert. That already exceeds S6's 70% demotion line with zero agent effort, and it lies inside unmeasured noise (C3).
   - The largest serial gain, about 1.6× on chain, is branch-misprediction removal. The cause is random row lengths, introduced by trimming every structure to a fixed nnz so harness buffers keep their shape.
   - That is a harness-shape artifact, not the dependency problem P7 exists to test. A model that writes a fixed-length row loop "wins" P7 without touching scheduling.
   - **Fixes:**
     - choose a timed regime with real scheduling headroom (wide or hubs);
     - report how much of each regime's gap is serial micro-optimisation versus parallel scheduling;
     - consider letting nnz vary (pad buffers to a maximum) instead of trimming.

3. **S8 is not met** (best 3.24× through the harness). The L3 claim rests on GPU launch cost per level. That is plausible, but per-launch cost by language is itself listed as TO VERIFY.

4. **The tolerance margin needs re-measuring at the new maximum depth.**
   - The quoted "0.004 of tolerance" comes from the old generator (chain depth about n/8). Depth now reaches n/3 ≈ 7×10⁵ at the timed size.
   - My rough estimate of the honest-order discrepancy on chain with uniform b:
     - σ_e ≈ sqrt(depth/width) · u · |x| · O(1) ≈ 300 · 1.1e-16 · 170 · 2 ≈ 1e-11;
     - against an absolute floor of 1e-10 for rows with |x_ref| < 1, that is a margin of about 0.1, not 0.004.
   - That is probably still safe, but the maximum `|x − x_ref| / tol` should be measured for the three must-pass orders at the maximum chain depth, over many seeds.

5. **Spec inconsistency on what may be carried across calls.**
   - P7 says "nothing can be carried from one call to the next".
   - P6 explicitly allows scratch, and P7's expert presumably keeps a thread pool.
   - **Fix:** use the same wording in all tasks: scratch and threads may persist; results and analysis keyed to inputs may not.

6. **Minor.**
   - The task.yaml comment calls the timed mesh call "mixed", but it is variant 3.

### Assessment

- **What was fixed:** the first review's top defect, cacheable structure, is genuinely fixed. Structure is per call, and the must-fail kernels cache on (n, nnz) and on a row_ptr hash.
- **What is now good:**
  - weak-memory race coverage (relaxed-flags kernel rejected in 20/20 evaluations, plus a passing acquire/release twin);
  - the F403 shortcut family (Jacobi, Neumann, block-Jacobi, windows) shipped and measured;
  - the spec wording on guaranteed algorithms.
- **Verdicts I accept:** the oracle is sound for its contract, and S2 genuinely passes.
- **What still fails:** the core intent, a regime-dependent scheduling decision with L3 gaps, cannot be shown under the current harness.

## Gate verdict audit (claimed → supported)

| Task | S2 | S4 | S8 |
|---|---|---|---|
| **P5** | fail → fail | "marginal" → **fail** (0.67 > 0.5) | met → met, but by threads alone |
| **P6** | partly → partly | pass → pass via clause 2 / sparse only | not met → not met (GPU claim) |
| **P7** | pass → pass | vacuous pass → **not established** | not met → not met |

SCORES: p5 6/10, p6 7/10, p7 5/10