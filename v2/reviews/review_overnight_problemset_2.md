# Second-round review of the revised `PROBLEM_SET.md`

## Summary

The revision is substantial and mostly well judged:
- Every one of the nine round-1 defects received a visible response.
- Most are fixed, and the fixes generally take the stronger option.
- The document is now honest about what it does not yet know:
  - Q1 on Hopper;
  - fallbacks when a language cannot express the starter;
  - CPU screening being necessary but not sufficient;
  - core versus optional problems;
  - effort.

What remains is a handful of technical slips and some incompleteness:
- Two slips were copied from round 1 into the revision (the P7 level count, and the scope of `compute-sanitizer`).
- The P9/P5 oracle has a smaller residual gap than before.
- The separation gates are vague.

## Status of the nine round-1 defects

| # | Defect | Status | Reason |
|---|---|---|---|
| 1 | Evidence misreported | **Fixed, one new omission** | See below. |
| 2 | P9/P5 "for any X" not checkable | **Mostly fixed** | See below. |
| 3 | Anti-recall rule unmet on L2 | **Fixed, minor table issues** | Fable's softened wording is in both §2 and S4. A per-problem table is added. P3 is relabelled a calibration rung with recall accepted. Residual problems are listed under new defect 6. |
| 4 | P7 shortcut guard | **Mostly fixed** | See below. |
| 5 | Separation rests on CPU | **Partly fixed** | See below. |
| 6 | Q1 reframing not disclosed | **Fixed** | §4 now states: byte reduction plus INT8/FP8 matrix instructions; 4-bit is storage only; unverified until S7; no Blackwell figures; narrows the PI's framing. |
| 7 | No fallbacks across languages | **Fixed** | See below. |
| 8 | Silent changes in the merge | **Mostly fixed** | See below. |
| 9 | Smaller technical points | **Mostly fixed** | See below. |

**Defect 1, evidence.**
- What is fixed:
  - 74 sessions are now sourced to STATUS.md and `analyze_signal.py`, and the 63-session brief is explained.
  - The Sonnet failure is backed by a concrete mechanism (output cut off at 8,192 tokens, then `RepeatedFormatError`, never judged), and STATUS.md agrees.
  - The Haiku first-version signal is restored.
- What is new: the claim that Haiku is the "one positive signal" omits that Opus's first version was wrong on 1 of 12 *textbook* tasks.
  - Pooled over the two models, first-version errors are 2 of 24 on twins and 1 of 24 on textbook tasks. That is no twin-specific signal at all.
  - Even Haiku's 2 of 12 against 0 of 12 is far from significant (Fisher p ≈ 0.48).
- "Not an agent failure" is also slightly strong. Sonnet chose to emit a whole file in one reply, and nobody knows whether it would have succeeded with a 32k limit. "Unjudged; harness limit" is the safe wording.

**Defect 2, P9/P5 oracle.**
- What is fixed: option (a) is adopted with a stated reason. Exporting the stored representation lets the judge compute Σⱼ|E_ij| exactly, which certifies the representation error.
- What remains:
  - **The budget split is unspecified.** The document does not say whether the check is Σ|E| ≤ e or Σ|E| + accumulation allowance ≤ e, nor who sets the allowance.
  - **Rounding inside `apply` is not covered.** For example, rounding V̂ᵀX to FP16 or FP8 before multiplying by Û depends on X. It is not part of the exported representation, and the "accumulation allowance" does not obviously cover it. It needs its own allowance or a rule (for example, intermediates in at least FP32).
  - **Agreement between `apply` and the export is still checked only on probes.** S2 has meanwhile lost "special-casing probes" (new defect 3).

**Defect 4, P7 shortcut guard.**
- What is fixed:
  - The shortcut family is named.
  - The guard is a measured condition per language (at least 2× slower in every regime).
  - The honest FP64 forward solve is a must-pass case.
  - The guard is checked again in S7/S8.
- What remains:
  - "Or it becomes the expert" does not say what then happens to P7's level and its dependency coverage. If the shortcut becomes the expert, P7 is no longer L3, and the set loses its only binding-dependency problem. The rule should read "retune the values, or demote P7 and report it."
  - The S1 row in §6 does not list the forward-solve must-pass case that §2 promises.
  - The level count used in the example is wrong (new defect 1).

**Defect 5, separation on CPU.**
- What is fixed: S6 is labelled "necessary, not sufficient," and S6-GPU is added for P6, P7 and P9.
- What remains:
  - The L2 prediction "40–85%" is still unjustified.
  - S6 *lost* Fable's quantitative pass rule. Fable required either a correctness gap or a gap of at least 2× in fraction of expert, and demotion if all models reach at least 70%. The revision says only "must show a gap."
  - S6-GPU has no pass criterion and no cost estimate. This matters because STATUS.md §5 says the API key expires today, with a $300 hard stop.

**Defect 7, fallbacks.**
- A fallback table covers the P6, P7, P9, P10 and P4 constructs.
- Starter time is measured per language.
- Astra's and Fable's caveats about starter cost are restored.

**Defect 8, merge faithfulness.**
- What is fixed:
  - P9's h = 32, the U and S controls, the budget grid as A301's free parameter, and reasons for dropping per-panel budgets and the Q3 label.
  - Attributions corrected, both effort estimates given, and P3 marked provisional in both §3 and §7.
- What remains:
  - Fable's R values for regimes B and C (R = 100 and R = 20) are dropped. They matter because amortizing the packing in `prepare` is the point of B.
  - P8 is tagged Q2 only in §3, yet it is cited as a Q3 instrument in §4.5.

**Defect 9, smaller points.**
- Fixed:
  - The tridiagonal wording: "to at most 0.38," 26 rows of overlap, cores of any length.
  - The reason for the drop (recall and coverage, repairable).
  - The P3 halo.
  - Effort and build order.
  - Core versus optional problems.
  - The determinism policy: logged, not failed, except on the exact family.
- Two items introduce errors: `compute-sanitizer` (new defect 2) and P4 (new defect 5).

## New defects introduced by the revision, most important first

1. **The P7 level count is wrong.** "About 380 wavefront levels … on the 27-point mesh family" applies the 7-point estimate (≈ 3N^{1/3}) to a 27-point pattern.
   - In natural order, the 27-point lower stencil includes predecessors (i+1, j−1, k) and (i+1, j+1, k−1).
   - A valid level function is therefore L = i + 2j + 4k, giving about 7N^{1/3} levels. For n = 2²¹ (N^{1/3} = 128) that is roughly 900, not 380.
   - The correction makes family G more launch-bound and changes the worked comparison against 150 sweeps that §2 uses to justify re-checking the guard.
   - The error was inherited from the round-1 review, but the chair adopted it as fact.

2. **`compute-sanitizer` racecheck is over-claimed as a Q3 instrument.**
   - Racecheck detects hazards in *shared memory* only. It will not see global-memory races, such as lost updates on the P6 mesh or stale reads of x in P7, which are the main Q3 cases.
   - Its use with Triton (launched from Python) and CUDA.jl kernels compiled at run time is plausible, but it is not marked TO VERIFY. That breaks the document's own rule 4.7.
   - **Fix:** state the scope; add synccheck and initcheck where relevant; put sanitizer support for each toolchain into S7.

3. **S2 dropped "special-casing probes."** Agreement between P9/P5 `apply` and the exported representation is still checked by probes, so this item should be restored. Ideally, probes should also be randomized per evaluation and hidden.

4. **§1 omits the Opus textbook first-version error** (detail under defect 1 above). The one-sentence fix: "first-version errors: twins 2 of 24, textbook 1 of 24 (Haiku and Opus); not significant; kept as an outcome to record."

5. **The P4 arithmetic is misstated.** "κ·n·u gives about 1.3e-12 at κ=32, n=64" is false: 32 · 64 · 1.1e-16 ≈ 2.3e-13. The 1.3e-12 figure needs the factor ‖L‖ (about √32). The decision to loosen to 1e-11 is fine, but S1 should still include right-looking and blocked must-pass variants.

6. **The §2 regime table is uneven.**
   - P10 is missing, although it is L3.
   - P5 has no "famous recipe," and Fable says none is known. The row mixes "fails the bound" with "is slower." Name the recipe the row tests (presumably uniform FP32 or INT8).
   - The P9 row ("one vector, single use") merges regime B (h = 1, many applications) with regime S (R = 1).

7. **Formatting break in §1.** "…kept as a recorded outcome. You then decided:" runs the PI's decisions into the evidence bullet list. A PI skimming it will read the decisions as part of the findings.

8. **Minor.** The repaired tridiagonal example (dᵢ = 1, aᵢ = 0.99, with no cᵢ) is bidiagonal. That is a first-order linear recurrence, solvable by a parallel scan, which is a different shortcut. Keep "cᵢ small" as in round 1, or drop the example.

## Rubric

| Criterion | Assessment |
|---|---|
| Hard as kernels | Good. The core (P6, P7, P9) is sound, and P3 is honestly labelled. |
| Recall | Good. The regime device is now applied per problem; small table defects remain. |
| Oracles | Much improved. The P9/P5 budget split and rounding inside `apply` remain open. |
| Three-language honesty | Good. Fallbacks are given and starter cost is measured. The sanitizer claim is unlabelled. |
| Levels and separation | Fair. S6 and S6-GPU have no thresholds, and the L2 prediction is unsupported. |
| Q1–Q3 | Good. The Q1 narrowing is disclosed; the Q3 sanitizer claim is overstated. |
| Faithful merge | Good. The B and C R values and the P8 Q-label are minor. |
| Readability for the PI | Good, apart from the §1 run-on. |
| Technical correctness | Fair to good. The P7 level count, racecheck scope and P4 arithmetic need correcting. |

A careful senior HPC researcher would sign this off once the following minor edits are made:
- Fix the level count and the racecheck scope.
- Specify how the P9/P5 budget splits between representation and accumulation, and how rounding inside `apply` is handled.
- Restore probe special-casing to S2.
- Put thresholds on S6 and S6-GPU.
- Correct the §1 first-version sentence.

None of these touches the design itself.

SCORE: 7/10