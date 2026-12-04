# Review of `team/PROBLEM_SET.md` (merged problem-set decision, 4 Dec 2026)

## Verdict

The structure is sound:
- Regimes with the minimum reported next to the mean.
- A `prepare`/`apply` contract.
- A shortcut guard.
- A Q3 ladder of three instrument strengths.
- Explicit screening gates.

The merge mostly keeps the stronger argument on each disagreement.

It is not yet ready for sign-off, for four reasons:
- The document misstates the evidence that motivates it.
- The flagship's oracle contract cannot be checked as written.
- The anti-recall rule in §2 is stated but not implemented on most L2 cards.
- Several technical claims inherited from the cards are inaccurate or under-argued. These are P7's shortcut guard, P3's halo, and the "drop" decision on the tridiagonal problem.

## Scores by criterion

| # | Criterion | Assessment |
|---|---|---|
| 1 | Hard as kernels, not math | Good for P4, P6, P7, P8 and P9. P3 is a well-known acoustic stencil in seismic imaging (reverse-time migration). It is fiddly, but it is a strong recall target. |
| 2 | Recall | The regime device is the right idea. It is applied unevenly (Defect 3). |
| 3 | Oracles | P6 and P8 tolerances are correct. P9 and P5 cannot verify their "for any X" contract (Defect 2). P4 is borderline (Defect 9). |
| 4 | Feasibility in three languages | The unknowns are listed honestly. Fallbacks are missing (Defect 7). |
| 5 | Levels and separation | The levels are plausible. The evidence that they separate models rests on CPU screening, which is what already failed once (Defect 5). |
| 6 | Q1–Q3 | Q2 and Q3 are well served. Q1 quietly drops the PI's "4-bit units" framing (Defect 6). |
| 7 | Faithful merge | Mostly faithful. There is one factual misreport and some silent drops (Defects 1 and 8). |
| 8 | Readable by the PI | Yes. It is clear and short. |
| 9 | Technical claims | The decay figure is correct, but the decision built on it is under-argued. The P7 guard and the P9 contract have real problems. |

## Defects, most important first

### 1. The motivating evidence is misreported (§1)

The brief says the signal test had about 63 sessions. It also says Sonnet's two incomplete twins had "no wrong version judged; probably ran out of steps."

PROBLEM_SET says:
- there were 74 sessions;
- "Sonnet's two misses were a harness bug."

Both statements contradict the source. A decision document must not upgrade "probably ran out of steps" into a diagnosed harness bug.

It also drops the one positive signal: Haiku's first judged version was wrong on 2 of 11 twins. That signal is relevant to whether first-version correctness separates models.

**Fix:**
- Quote the brief's numbers and wording.
- Keep the Haiku first-version observation.
- If there is newer evidence (74 sessions, a found bug), cite where it comes from.

### 2. The P9 contract cannot be verified as stated (§4.4, "for any input block with entries ≤ 1")

The contract requires the per-row absolute bound to hold for every X with entries at most 1. The judge, however, only sees `apply` outputs on probe panels.

- **Representation error.** The worst case for row i is X = sign(E_i), where E = Â − A is the error matrix. That sign pattern differs per row, so no single probe finds every row's worst case.
- **Unit-vector probes.** These recover columns of E only for sampled columns. They also miss accumulation rounding, which depends on X.
- **Probe detection.** A `prepare` that inspects nothing about future X is fine. An `apply` that detects probe structure (unit vectors, ±1 panels) is not excluded by the contract. S2 mentions "special-casing probes" but does not close it.
- **Net effect.** The oracle can only falsify; it cannot certify. A solver whose representation error is 2e on unprobed columns passes.

P5 has the same problem ("for any x").

**Fix:** pick one of the following.
- **(a) Export the representation.** Require `prepare` to export a dequantizable representation (per-tile formats, scales, packed factors) in a documented layout. The judge then computes Σⱼ|E_ij| exactly per row. It also checks that `apply` on random panels agrees with that representation within an accumulation allowance stated in the spec (for example, FP64 accumulation of the products).
- **(b) Weaken the contract.** Make the bound per supplied X and accept that reuse is then partly accounting. This was Astra's position.

Either way, state which one was chosen and why. The current text adopts Fable's contract without Fable's oracle being adequate for it.

### 3. "In at least one regime the famous recipe must lose to the plain starter" (§2, S4) is not met by most L2 cards

The rule is stated as universal for L2 and above.

**Where it is met:**
- P6 regimes (d) and (e).
- P7 families C and W (W near 1×).
- P8 regime (d).

**Where it is not met:**
- **P3.** It has no regime in which fusion or z-streaming loses to the two-launch starter. Such a regime would be unnatural for a stencil.
- **P4.** Regime (b) punishes any single mapping relative to the expert, not relative to the starter.
- **P5.** The ε = 1e-14 control makes the recipe fail the bound, not lose on speed.

Fable's S4 already softens the rule to "or reaches under half the expert in one regime." PROBLEM_SET's S4 drops that clause, so the gate as written would reject P3 and P4.

**Fix:**
- Adopt Fable's softened wording in both §2 and S4.
- List, per card in a one-line table, which regime does the anti-recall work.
- For P3, either add a regime where the recipe's tuning is wrong, or label P3 a structured-reuse calibration rung with recall accepted.

### 4. The P7 shortcut guard is under-specified and partly in tension with its own values

**Iteration count.** "Tuned so that a Jacobi-style sweep needs more than 150 iterations" (Fable's card) is the only quantitative guard. It does not ensure the shortcut is slower than the expert, which is the rule in §2.

In family G (an incomplete-Cholesky pattern on a 27-point grid), natural order gives about 3N wavefront levels. For n = 2²¹ that is about 380 levels of about 5,000 rows each.

| | Launches | Approximate cost |
|---|---|---|
| Level-scheduled starter | ~380 | Launch overhead alone ≈ 2 ms (C++) and more in Python/Julia |
| Jacobi, 150 sweeps | 150 full SpMVs over ~31M nonzeros | ~150 × 0.1 ms ≈ 15 ms, but only 150 launches |
| Jacobi in Triton | 150 | Can be competitive, because launch cost per language is unknown |

Whether the shortcut wins is therefore language-dependent. That is exactly what S7 has not yet measured.

**Tension with well-conditioning.** For a triangular L, slow Jacobi convergence means a large ‖D⁻¹N‖ along long dependency paths. That means growth in L⁻¹. A pointwise tolerance of 1e-10·max(1, |xᵢ|) may then fail honest solvers in the same way Fable argued for the tridiagonal problem.

**Missing shortcuts.** Only Jacobi is named. Block-Jacobi, truncated Neumann series and windowed truncation are other shortcuts, and they are not listed.

**Fix:**
- State the guard as a measured condition per language: the best shortcut submission is at least X× slower than the expert in every family.
- Name the shortcut family to be shipped.
- Add a must-pass check that an honest FP64 forward solve stays within tolerance on the tuned values. This check belongs in S1.

### 5. The separation evidence still rests mainly on CPU screening (S3, S5, S6)

The set is being redesigned because CPU sessions did not separate models. S6 runs the separation pilot on CPU again. Yet the difficulties that define L3 and L4 are mostly GPU-specific:
- atomic contention;
- launch count;
- register spills;
- tensor-core reachability;
- races that only appear on the GPU.

Those are exactly what CPU proxies cannot show, as the cards themselves admit.

**Fix:**
- State explicitly that CPU separation is necessary, not sufficient.
- Add a GPU separation pilot (S6-GPU) on at least P6, P7 and P9 before any problem is final.
- Justify the L2 prediction ("spread 40–85%") with something other than hope.

### 6. Q1 framing departs from the PI's question without saying so

The PI's Q1 concerns "8-bit and 4-bit units as the fast path."

- On the H200, 4-bit is (per F404c, unverified) storage-only.
- P5 deliberately uses no tensor cores ("precision buys bytes").

The main document never tells the PI either fact. Q1 is thus partly reframed from arithmetic-unit selection to byte reduction.

**Fix:** add two sentences to §1 or §3:
- On Hopper, Q1 is tested as byte reduction plus INT8/FP8 matrix instructions.
- 4-bit arithmetic is out of reach on this device. This is to be verified in S7, and the claim must not rest on Blackwell figures.

### 7. Three-language fairness: unknowns are listed without fallbacks

**P6.** The Triton starter depends on FP64 `atomic_add`. Fable gives a fallback (a gather-form starter, with the difference reported); the chair omits it.

**Starter cost.** Astra and Fable both note that the "same" starter schedule costs differently across languages. Astra notes that a Triton program already vectorizes its owners. Fable notes that launch cost differs per language for staged problems. Neither caveat appears.

**Missing inexpressibility claims.** The §4.6 list leaves out:
- cross-block spin-waits in Triton (P7's expert);
- lane shifts in Triton (P10).

**Fix:**
- Extend §4.6 to cover every inexpressibility claim on the cards.
- Give the fallback starter for each.
- Report starter time per language as a measured number.

### 8. The merge silently changes or drops proposal content

**P9 regimes are mixed.** The document says "four named regimes," which is Fable's B, C, U, S. It then gives "panels of 16–64," which is Astra's range; Fable's C uses h = 32. The two controls, U and S, are not named.

**Error budgets are unresolved.** Astra proposes {1e-7, 1e-4, 1e-2}; Fable proposes {1e-3, 1e-6, 1e-9}. Fable's objection that budget placement decides whether adaptivity can win is the crux of the kill rule. The document does not resolve it.

**Other silent drops:**
- Astra's Q3 label on P9 is dropped with no reason. Fable's argument would suffice: one owner per output row means no race.
- Astra's per-panel mixed budgets are dropped without explanation.

**Attribution:**
- "Regimes instead of twins (A302, F402)": the requirement that the recipe must lose, and the geometric-mean scoring, are Fable's only.
- P9's effort is quoted as Astra's 10–15 person-days. Fable's estimate of 12–18 is omitted.

**P3 is treated as both decided and open.** §3 drops A309 for P3, yet §7 lists "P3 versus Astra's P3" as open.

**Fix:**
- Fill in P9's h values, budgets and controls.
- Give a one-line reason for each silent drop.
- Fix the attributions.
- Either decide P3 or mark it provisional in §3.

### 9. Smaller technical points

**Tridiagonal decay wording (§3).**
- The figure is correct. Worst case a = c = 1, d = 3 gives a Thomas multiplier at most ρ = (3 − √5)/2 ≈ 0.382, from the fixed point of ρ = 1/(3 − ρ). Then ln(1e-11)/ln(0.382) ≈ 26 rows.
- "Shrinks by at least about 0.38 per row" reads as "by 38%." The correct statement is "to at most 0.38 of its value per row."
- "Windows of about 30 rows" is wrong: it is about 30 rows of *overlap* on each side; window cores can be any length.

**The tridiagonal drop is under-argued.** Fable's claim that weaker dominance "fails honest solvers" holds for symmetric weak dominance under an *absolute* tolerance. It does not hold for one-sided dominance with a relative tolerance. For example, dᵢ = 1, aᵢ = 0.99, cᵢ small gives decay 0.99 per row and ‖A⁻¹‖∞ ≈ 100. That needs about 2,500 rows of overlap, with modest conditioning.

**Fix:** either say A312 was dropped for recall and coverage reasons (P7 covers dependency), or note that it is repairable and was not preferred.

**Determinism check (§4.5).** Correct atomic kernels are legitimately nondeterministic. The document does not say whether a bitwise mismatch is logged or failed. Two runs also rarely expose a rare race; Fable proposed 20.

**Fix:** "logged, not failed, except on the exact family." Use 20 repeats. Add `compute-sanitizer` racecheck/memcheck runs, which apply to all three toolchains' CUDA binaries, as a Q3 instrument.

**P4 entrywise tolerance.** With κ ≤ 32 and n = 64, the worst-case factor perturbation is about κ·n·u·‖L‖ ≈ 1.3e-12. That is at the 1e-12 absolute floor for small entries.

**Fix:** S1 must-pass runs with right-looking and blocked variants, or loosen to 1e-11.

**P3 halo (Fable's card).**
- A fused step needs new v on about a 4-cell halo, which needs old p on about a 7–8-cell halo.
- Two steps per pass need about 15–16 cells, not 8.
- The tile-size and spill analysis depends on this.

**Total effort and schedule.** The cards sum to roughly 55–70 person-days. "Building P6, P7 and P5 tonight" (≈ 18–21 person-days) is not credible.

**Fix:** state the total and the order of build.

**"Few problems."** Ten problems sits against the PI's "one very hard problem is worth more than many weak ones." The brief allowed 8–10, but the document should say which problems are core and which can be cut.

## Chair's claims checked

| Claim | Status |
|---|---|
| Tridiagonal decay ≈ 0.38 per row (§3) | Arithmetic correct. Wording and window size inaccurate. "Drop" not argued against repair. |
| SpTRSV shortcut guard (§2, P7) | Principle correct. As specified (Jacobi > 150 iterations) it does not ensure "slower than the expert," it is language-dependent, and it conflicts with stability. |
| P9 contract (§4.4) | "For any X" cannot be verified by the probe oracle. Budgets and regimes are unresolved. The kill rule is fine. |
| P6 tolerance and exact family | Sound. (m+16)·2⁻⁵²·S covers every summation order plus weight rounding. The dyadic family is exact under the 2¹⁷ cap. |
| P8 tolerance | Sound. |
| Signal-test summary | Contradicts the brief. |

SCORE: 6/10