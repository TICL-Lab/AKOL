# Review of the screen 4 conclusions (P5/P7 rescreen)

## 1. Screen 4 numbers against the raw data

**What checks out.** Tables 4.1–4.3 match screening_screen4.txt line by line: scores, minimums, steps, costs and submissions.
- All six medians recompute correctly: 4.04, 5.77, 7.14, 1.09, 2.00 and 2.00.
- Per-session costs sum to $46.65, against $46.64 stated. That is rounding.
- Range claims check out:
  - P5 decay_r1: Opus 3.71–5.05; Haiku 3.92 once, otherwise 1.38–1.88; Sonnet 3.78 and 4.15, otherwise 1.62–1.67.
  - P7: Haiku wide_r1 0.69–1.02; mesh and chain 0.75–1.94.

**Errors and unverifiable points:**
- **Step range.** "Sessions used 41-60 of 60 steps" is wrong. Haiku P7 session 3 used 30 steps. Its score of 1.01, with every regime at 0.99–1.03, suggests it essentially resubmitted the starter. Worth a look.
- **Regime labels cannot be checked.** The raw analyzer output has no regime column names. The mapping to wide/hubs/mesh/chain/wide_r1 and decay…decay_r1 is taken on trust. Screen 1 used a different P7 column order, so confirm the mapping in `analyze_screen.py`.
- **Step-budget evidence is thin.** Only 3 of 16 Sonnet/Opus sessions hit 60 steps (Opus 2, Sonnet 1). The hedge "may still bind" is fair, but the evidence for it is weaker than the screen 1–3 claim of 16 of 34 at the cap.

## 2. Do the conclusions follow?

**The p-values are correct.**
- Complete separation in a 4-vs-4 exact two-sided Mann-Whitney test gives p = 2/70 = 0.029.
- Sonnet vs Opus and Sonnet vs Haiku on P5 each have U = 2, giving 8/70 = 0.114.
- The P7 separations (Sonnet minimum 1.78 and Opus minimum 1.90, both above Haiku's maximum of 1.37) are complete, so p = 0.029 each.

**Interpretation problems:**

- **Multiple comparisons are understated.** "Not corrected" undersells the issue. 0.029 is the smallest p-value a 4-vs-4 exact test can produce. With six pairwise tests (3 pairs × 2 tasks), no result survives Bonferroni or Holm (threshold 0.0083), and none could.
  - The defensible framing is replication. P5 Opus > Haiku was predicted by screens 1–2 and confirmed here, so it is the one quasi-confirmatory test.
  - P7 Haiku < {Sonnet, Opus} contradicts the screen-3 hypothesis, so it is exploratory.

- **Sessions may not be independent.** The rank test treats sessions as independent. With three sessions running at once, timing noise is correlated within time windows, so the p-values are optimistic in an unknown direction.

- **"The separation is again mostly the compress-or-not decision" is an overclaim.** Compare Opus and Haiku medians per regime:

  | Regime | Opus ≈ | Haiku ≈ | Ratio |
  |---|---|---|---|
  | decay | 9.5 | 5.4 | ≈1.8× |
  | uniform | 10.8 | 4.7 | ≈2.3× |
  | loud | 9.6 | 4.2 | ≈2.3× |
  | tight | 4.2 | 4.5 | ≈0.9× |
  | decay_r1 | 4.3 | 1.8 | ≈2.4× |

  decay_r1 contributes roughly a quarter to a third of the log gap. The 32-product regimes contribute the rest. The claim held better in screen 2 than here.

- **OVERVIEW infers behaviour from speedups.** "Opus makes the right 'do not compress' choice" is inferred from speedups, not from reading code. Haiku's 1.38–1.88 is above the starter, so it is not the screen-2 picture of "compressed anyway, starter speed" (0.87 and 1.08).

- **"Sonnet and Opus are level" on P7.** This is acceptable as "not separated" (heavily interleaved values). It is not evidence of equality.

- **"Screen 3's 'Opus leads' did not hold."** Between screens 3 and 4 the step budget (40 → 60) and the harness both changed. Screen 3 had n = 2 with one failed Sonnet session. The defensible statement is "screen 3's lead was not reproduced under 60 steps." It is not a refutation.

- **One Opus chain value of 1.94 "close to the serial rewrite".** This is a single value under concurrent load. Treat it as an anecdote until re-timed.

## 3. Do the three documents agree?

TABLES' screen-4 block and STATUS's screen-4 bullets agree. The rest of STATUS §8 and parts of OVERVIEW contradict them.

**STATUS "What can be said, and how firmly" is stale:**
- It says Haiku is below Sonnet and Opus on P5 "and the ranges do not overlap… Haiku's best is 5.3, the larger models' worst… 6.1." Screen 4 broke this: Sonnet 4.21 is below Haiku 4.51 and 4.46.
- It still says that on closed P7 "Opus is ahead."
- The recommendation's parenthetical "screen 4 confirmed P5 and settled P7" overclaims. Screen 4 confirmed Opus > Haiku only, and weakened Sonnet > Haiku. "Settled" is too strong at n = 4, uncorrected and concurrent.

**STATUS money is stale.** "About $180 spent, $120 left" predates screen 4. Add ~$47, giving ~$227, which matches OVERVIEW's ~$230. The STATUS header ("early morning") also predates content timestamped 14:07–20:00.

**OVERVIEW has three problems:**
- The heading bullet "**P5 separates the models**" conflicts with its own rescreen bullet (Sonnet overlaps both) and with TABLES ("separates Opus from Haiku").
- The earlier P7 bullet "Opus leads" stands unflagged above the bullet that retracts it.
- Its recall range "3.2–3.5×" omits Haiku's 2.68 on fixed P5. TABLES says 2.7–4.9.

**STATUS and TABLES describe Opus recall failures differently.** STATUS calls them "parse failures… unscored, not shown to be wrong"; TABLES calls them "cut off". Pick one account, backed by the logs.

## 4. Are the caveats stated honestly?

- **Concurrency.** Stated in all three documents, but there is no attempt to size it.
  - The cheapest fix costs nothing in API spend: re-time the 24 final kernels serially on a quiet machine.
  - This matters most for P7, where the Haiku-to-large-model gap is about 0.6–1.0×.
- **Multiple comparisons.** Stated as "not corrected", which is honest but incomplete (see section 2). Say plainly that no screen-4 result survives correction at this n.
- **Step budget.** Stated, with a minor error (30, not 41).
- **Task versions.**
  - Correctly noted that screen 4 reuses the screen-2 P5 and screen-3 P7 versions.
  - "P5 separates Opus from Haiku in every screen" pools across task versions, step budgets and harness versions. True per screen, but say so.
- **Experts not ceilings.**
  - Stated honestly.
  - The P7 claim "all below our expert (2.69)" compares screening-condition timings with an expert timed at build time under different load. Flag this.
- **Recall.** The Opus limitation is stated, but its mechanism is described inconsistently (see section 3).

## 5. What the PI still needs

1. **Quiet-machine re-timing** of all screen-4 final kernels, one at a time. This separates timing noise from agent variance at $0 API cost.
2. **A pre-registered primary comparison** per task (P5: Opus vs Haiku; P7: large models vs Haiku), with corrections applied to the rest. Use n ≥ 5–6 per cell if any corrected claim is wanted. 4 vs 4 can never reach Bonferroni significance across six tests.
3. **Code-level verification of the "regime decision" story.** Read the final P5 kernels: do they branch on R or on compressibility? Also check Sonnet session 3's flat 4.0–4.7 profile and Haiku P7 session 3.
4. **Harmonised documents.** Fix the stale STATUS §8 sections, the money figure, the OVERVIEW P5 heading, the superseded Opus-leads bullet and the recall range.
5. **Expert re-measurement** under screening conditions, and the recall-parser fix (both still open).
6. **Confirmation of the regime-column mapping** in the analyzer.

## Overall

The raw numbers are reproduced faithfully and the p-values are computed correctly. The main problems are interpretive:
- the "mostly decay_r1" overclaim;
- a correction caveat that understates that nothing survives correction;
- stale, contradictory sections in STATUS and OVERVIEW that a PI reading quickly would take at face value.

These are fixable in an hour.

SCORE: 6/10