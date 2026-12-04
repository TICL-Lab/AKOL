# Review: p7-sptrsv, round 5 (chained solves, mirrored coupling)

## Summary

The mirrored coupling is a sound fix for the hole that screening found. I checked the dependency argument family by family and could not overlap consecutive steps by more than about one level:

- **Wide:** step k's level-0 chain roots, rows 0..n/10, mirror onto step k-1's last level.
- **Hubs:** seg₀ mirrors onto seg_K.
- **Mesh:** plane 0 at level ℓ mirrors onto the last plane at level about D−ℓ.

So step k cannot start until step k-1's final level is complete, which closes the lane-batching shortcut. The per-row, sign-only coupling also stops rounding errors from compounding across steps. That is elegant: the check stays exact while the chain still forces sequential solves.

The remaining weaknesses are not in the oracle:

- the regime "decision" can be fingerprinted;
- the measurements come from a loaded machine at nice 19;
- the expert is not a reliable ceiling;
- S3, S5 and S6 have still not been run under the new coupling.

## (b) Oracle soundness

I traced `check` through the cases that could go wrong and found no false reject or false accept.

**Sign mismatch, then re-agreement.** Suppose the candidate's step-1 signs differ, so step 2 is re-solved. At step 3 the candidate's signs may again match `ref["xs"][2]`, even though the reference's step 2 came from a different b₂. Using `ref["xs"][3]` is still correct, because b_k depends only on sign(xs[k-1]) and not on the values. Correct.

**Last step.** When the signs match, `ref["x"]` was built from the same b_{R-1}. Correct.

**Signed zeros and NaN.**
- `np.sign(-0.0)` gives -0.0; `array_equal` treats it as equal to 0.0, and `head + (-0.0) == head`. Consistent with the spec's sign(±0) = 0.
- A NaN at step k-1 fails at step k-1 itself, since `not r <= 1` holds. It never reaches the re-solve path.

**Near-zero freedom.** A candidate can steer b_{k+1} only by writing a value within about 1e-9 of a true value that is itself within 1e-9 of zero. That freedom is harmless: every later step is still checked against an exact solve built from the candidate's own signs.

**Odd n.** With m = (n+3)/4, the last chain row 4(m-1) is at most n-1. Correct.

**Minor oracle defects:**

1. **The tolerance margin is measured only on the chain family.** The round-5 figure at 4M uses just 6 seeds, and the spec's "under a fifth" rests on the round-4 figure of 0.19, measured under the old coupling.
   - Hubs with impulse b (hub rows of 16k entries summing ±1e3 spikes with cancellation) and mesh with impulse b are unmeasured.
   - I expect them to be safe: 2·10⁴·u ≈ 4e-12 relative per row.
   - Fix: run `tol_margin.py` over all four families and both b kinds, with ≥20 seeds at 4M.
2. **`levels()` and the Python fsum path run on every timed repetition.** At 524k rows this takes about 1–2 s. It is outside the timed window, but it widens the gap between paired timings, which is Astra's harness point 4. Cache the level analysis per case.

**Is the relaxed-flags rejection counted correctly?** The race-catch evidence (12/12) is all at small hidden cases. Astra's point stands: separate `wrong` from timeout and protocol failure in the reported counts.

## (d) Cheats and unintended shortcuts, most severe first

**D1. Regime fingerprinting replaces the scheduling decision (moderate–serious).** The scored set is fixed and fully separable without any analysis:

- R = 1 occurs only in wide_r1.
- R = 8 occurs only in chain.
- At R = 32, nnz/n identifies the family, because the target is fixed by (n, family): about 6.6 for chain, 9.4 for wide, 8 for hubs and 13 for mesh.

A kernel such as `if (R==8) serial; else if (R==1) …; else switch(nnz/n)` makes S4's "decision" by table lookup. The spec says sizes are undisclosed, but per-regime feedback from `run` (plus Astra's leaked `regime-<name>` paths, not yet fixed) makes the table learnable within 10 runs. This is the same issue Astra raised for round 2, and the card does not answer it.

Fix:
- draw R per regime from overlapping ranges (for example chain R ∈ [6,40], the others [8,48]);
- add explicit-zero off-diagonals, which the spec would need to allow, or pick a common nnz/n target across families, so density does not reveal the family;
- add at least one scored or hidden-large case where a shallow family is padded to chain-like density.

**D2. Speculative batching was not ruled out by measurement (low–moderate; needs one number).** The argument "z fresh ⇒ no fixed point" does not address speculation:

- guess every sign field (for example, all equal to step 0's);
- solve all R right-hand sides in one multi-RHS pass over L;
- verify each step and redo from the first mispredicted step.

My estimate is that consecutive x_k are correlated at about 0.97. Most of the variance comes from b and from a stable sign field; only z changes, on a quarter of the rows. That gives a per-row flip probability of several percent, which means thousands of flips among about 131k chain rows. Every step would then mispredict, and because influence does not decay, corrections are full solves. So I expect no gain. Fix: measure the per-step sign-flip count in each scored regime and state it in the card. If any regime has zero flips over many steps, speculation wins by about R×.

**D3. Residual work that can be skipped or hoisted (small, already disclosed).** Two kinds of rows need not be recomputed every step:
- rows independent of every chain row (under 8% of a wide solve);
- non-ancestors of chain rows at intermediate steps.

Acceptable as disclosed.

**D4. Mixed hidden cases allow legal two-step overlap.** chain_k depends on mesh_{k-1}, which depends on chain_{k-2}, so chain blocks of consecutive steps can run concurrently. These cases are not timed, so this is no speed hole. It does mean that cross-step race coverage at large n rests entirely on the timed-repetition checks, not on the hidden-large cases. State this. Alternatively, make mixed cases non-block-diagonal, for example by linking blocks with one column.

**Caching and replay.** The fresh structure per call, poisoned outputs, and the two cache kernels together close cross-call reuse. No further issue.

## (a) Spec

The spec is precise and fair. The order of addition, the mirrored index, sign(±0), the rebuild from the candidate's own `xs`, the persistence rules and the output state are all explicit, and so is the statement that analysis may be shared across the R solves.

Nits:
- **Coverage overstated.** "Any order… is guaranteed to pass" is backed by margin data on one family only (D-oracle 1).
- **Row-length bound vs generator.** The stated bound is 20,000 entries per row, but the generator caps rows at 16,000, so the spec bound is never tested.
- **R disclosure.** "Most use a chain of a few tens of solves" is roughly true (4 of 5 regimes use R ≥ 8), but it underspecifies R = 8. This is fine if D1's fix makes R vary.

## (c) Starter

The starter is fair. It is textbook forward substitution: one thread, the mirrored read from `xs` going backward (prefetcher-friendly), and only negligible `i%4` overhead. It never reads poisoned x entries.

One unexplained jump between rounds needs an answer:

| Regime | Round 4 starter | Round 5 starter | Change |
|---|---|---|---|
| hubs | 118 ms | 207 ms | +75% |
| mesh | 111 ms | 172 ms | +55% |
| wide | 115 ms | 147 ms | +28% |

If load alone were the cause, I would expect a uniform shift. A regime-dependent one suggests either a code effect of the mirrored read or a scheduling effect (see E1). Either way, every speedup in the table depends on it.

## (e) Gate verdicts

**E1. Measurement validity undercuts all three verdicts (moderate).**
- Timings were taken at nice 19 on a 4P+6E Apple M5 while other agents ran.
- On macOS, low-priority threads are steered to E-cores. A single-thread starter on an E-core, against a 6-thread expert spread across both core types, inflates parallel speedups unpredictably.
- The A/A band is a within-evaluation, per-repetition statistic. It does not capture cross-evaluation drift: the expert's wide speedup moved 3.73 → 4.19 between rounds, and hubs moved 2.13 → 2.82.

Fix: re-measure on a quiet machine at normal QoS (or with a P-core-pinned QoS class), using ≥3 independent evaluations per kernel, and report the spread of speedups across evaluations.

**S4 (claimed: established).** Supported literally:
- the recipe loses on wide_r1 (0.61×), chain (0.03×) and mesh (0.65×);
- it wins on wide (3.36×) and hubs (1.76×).

The chain loss is robust. The mesh figure swung from 0.97 to 0.65 between rounds, which is noise-sized. The wide versus wide_r1 contrast depends only on R, an explicit argument, so the "decision" is shallow (D1). I accept S4 for a CPU screen with that caveat.

**S2 (claimed: pass).** Supported for the F403 iteration family: block-Jacobi is 2.6–11× slower than the expert, while Jacobi and Neumann are wrong or slow. Supported only weakly for step overlap:
- The 1.10× "adapted screening kernel" is the authors' minimal edit, not an adversary's best response. The original hole came from an agent, not from review.
- Until a screening run under the mirrored coupling exists, and D2's flip rate is measured, call this "closed by construction (critical-path proof), unconfirmed adversarially".
- The critical-path proof itself is convincing, and so are the tests at R = 3–4.

**S8 (claimed: borderline, not claimed).** The verdict is honest and correct. 4.19 × 0.948 ≈ 3.97, round 4 measured 3.73, and E1 makes even that uncertain. L3 status remains a GPU launch-cost claim, still unverified per S7.

**Unclaimed but relevant:**
- **The expert is not a ceiling.** It loses to its own serial branch-free variant on chain (17.1 vs 20.8 ms). An agent beat it by about 3× under the old coupling. It only modestly beats the recipe on hubs.
  - "Fraction of expert" can exceed 1, which breaks S6's 70% rule.
  - The serial branch-free kernel alone reaches 1.44/2.69 ≈ 0.54 of the expert's score.
  - Fix: build the hybrid expert (level schedule on shallow graphs at large R, sync-free pipeline otherwise, serial on thin graphs), and take the best per regime as the reference.
- **Chain's whole gap is a branch-prediction artifact** of random row lengths (round-3 decomposition). That is one-fifth of the score measuring a generator side effect. Equalize row lengths in chain (fixed k per row) or drop chain's weight. Either way, report the decomposition again for round 5.
- **S3, S5 and S6 remain unrun** under the current design. The screening run is useful partial S5 evidence, but it is from the superseded coupling.

## (f) Difficulty and fit

**Difficulty as a kernel.** The task is genuinely hard and on-intent:
- dependency-depth scheduling;
- sync-free flags with acquire/release semantics (Q3), with a race actually caught;
- hub rows;
- amortizing analysis over R solves, standing in for PROBLEM_SET §4.1's prepare/apply split, with R = 1 and R = 32 both scored.

**Fit with PROBLEM_SET.**
- The F403 guard is real: there is no decay of influence, and the honest solve stays within about 0.02–0.19 of tolerance.
- On the GPU the chained form strengthens the launch-cost argument (R × depth sequential levels).

**CPU-proxy weaknesses.**
- The proxy shows only about 2.7× geometric-mean headroom, and much of it is serial micro-optimization outside wide.
- The regime choice is fingerprintable (D1).

Both are acceptable for a screening pilot as long as they are labelled.

## Ranked fix list

1. **D1:** randomize R per regime over overlapping ranges, decouple nnz/n from family, and fix the leaked regime path names (harness).
2. **E1:** re-measure on a quiet machine at normal QoS with multiple independent evaluations, and explain the regime-dependent starter slowdown.
3. **S5/S6 pilot:** run a screening pilot under the mirrored coupling. It is the real test of S2 for step overlap and of the expert's ceiling.
4. **Hybrid expert:** build it so that "fraction of expert" stays at or below 1, or report best-of per regime.
5. **D2:** measure and report per-step sign-flip counts per regime.
6. **Tolerance margin:** cover all families and both b kinds, with ≥20 seeds at 4M, under the mirrored coupling.
7. **Chain regime:** remove the row-length branch artifact, or report its share of the gap.
8. **Cleanup:** make mixed hidden cases non-block-diagonal, or document that cross-step races at large n are covered only by timed checks. Split race-catch counts by cause.

## Verdict

The oracle and spec are now strong. I found no false accept or false reject, and the mirrored coupling is a correct and well-tested fix. The task is acceptable for a CPU screening pilot once D1 is addressed and the timing is redone (E1). The gate evidence is honest but noisy.

SCORE: 7/10