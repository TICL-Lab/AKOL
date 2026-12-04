# Review of STATUS.md §8: screening tables and conclusions

## 1. Do the numbers match the raw data?

**The tables are correct.** I checked:
- every screen1 median and range, and every screen2 and screen3 per-session value;
- session counts (27/18/6) and costs ($29/$21/$6.7, summing to $56.36);
- "no failed sessions" in screen2;
- the pooled P6 medians (2.12 / 2.73 / 2.95, range 1.74–3.69);
- the step-limit counts (Opus 9/17, Sonnet 7/17, Haiku 1/17);
- the recall values and the parse-failure count (7 failures: 6 of 7 Opus calls, 1 Sonnet call).

**The prose has errors, mostly in the new per-regime section:**

| Claim | Raw data | Verdict |
|---|---|---|
| P5: "in the regimes with 32 products, Haiku reaches 5-6 and Sonnet and Opus 8.5-12" | The `tight` regime is also a 32-product regime. There Haiku scored 3.03/6.04, Sonnet 4.03/5.78, Opus 3.59/3.65. Haiku `loud` was 4.75. | **Wrong as stated.** It describes three of the four 32-product regimes. Sonnet and Opus are roughly at Haiku's level in `tight`, so that regime also deserves a sentence. |
| P7 closed: wins are in wide, hubs, wide_r1, "where Opus is highest in both sessions" | wide: Opus 2.79 < Sonnet 3.14. hubs: Opus 2.33 < Sonnet 2.37. Only wide_r1 holds (3.71/2.92 vs 2.81). | **Wrong** for wide and hubs. |
| P6 sparse: "mostly 1.0-1.5" | Two screen1 sessions are below the starter (0.90, 0.91). Two others are at 1.55 and 1.59. | **Minor.** Say "0.9–1.6, two sessions below the starter". Mapping screen1's `regime5` to "sparse" is also an assumption and should be stated. |
| P7: "a legal serial rewrite reaches 1.88 in chain"; expert "1.91 in mesh" | Neither number is in either data file. The expert line gives only 2.69 geomean / 1.75 min. | **Unverifiable.** Cite the source. |
| "What changed": "all three models pipelined several solves" | The conclusions bullet says only Sonnet's kernel was read: "I did not read the other five." | **Internal contradiction.** The data support "all three beat the expert on that version", not "all three pipelined". |
| Money: "Trials about $146: signal test $68, Fable $27, screening $56, smoke <$1" | These components sum to about $151, and the total then becomes about $182, not $175. §5 says the signal test cost about $51. | **Arithmetic and consistency error.** This is outside the screening conclusions, but it is in §8 and the PI has a hard stop. |

## 2. Do the conclusions follow, given n = 2–3 per cell?

**The main bullets are appropriately hedged and mostly follow.**
- **P5 separation.** It holds within each version:
  - Screen1: Haiku max 5.29 vs others' min successful 6.30.
  - Screen2: Haiku max 4.18 vs others' min 6.09.
  - Excluding the imputed failure is disclosed.
  - Calling it "the only clear one, still 2–3 per cell" is right.
- **P6 "no reliable separation".** Correct. Pooling is justified: the wording-only change and the same regime count make the two versions comparable.
- **P7 "promising, not yet characterized".** Correct. "Opus ahead in both sessions" is true at the geomean level.
- **Experts not ceilings.** Supported for P5. "About the expert's 2.68" on P6 slightly understates: Opus reached 3.26 and Sonnet 3.69 in screen1. The measurement-condition caveat is present.

**Remaining overclaims:**
1. **"Their scores are lower bounds"** (step limit). This is too strong. A budget-saturated session suggests the ceiling might be higher. It does not make a noisy, best-of-N timed score a lower bound. Use "may be budget-limited".
2. **"Haiku prepares anyway"** (P5 decay_r1). This is a mechanism claim. It is inferred from two regime scores, with no cited code reading.
   - Nothing in the data shows what Haiku did.
   - The interpretation that "preparation cannot pay" in decay_r1 is also strained: Sonnet reached 5.87 and Opus 4.15 there. Either something other than preparation drives wins in that regime, or preparation can pay.
3. **"So no model found the per-regime choice" (P7 chain).** This is plausible, but it is inferred from scores at n=5 successful sessions. The comparison point (1.88) is unverifiable.
4. **Recall parse failures "are not wrong kernels".** These replies are unscored, not established as correct. A model that does not emit a code block may also be a model behaviour, not purely a harness fault. "Must be fixed before Opus recall means anything" is right in spirit.

## 3. Sample size and measurement condition

These are well stated:
- 40 steps, CPU/C++, three models concurrently on one laptop;
- the score definition (geomean of the best correct submission, not floored);
- failures imputed as 1.0 and listed;
- a "median of two" is a mean;
- regime counts differ across versions;
- recall is n=1 and floored at 1.

**One measurement point is missing.** The score is the *best* correct submission under noisy timing. That selection inflates scores, and inflates them more for sessions with more submissions (winner's curse). Add a sentence, and ideally re-time each session's final kernel on a quiet machine.

## 4. Caveats

| Caveat | Handling |
|---|---|
| Task versions changed between screens | **Good.** Separate tables, explicit non-comparability, pooling only where justified. |
| Noisy concurrent timing | **Good.** Stated, and it feeds the recommendation. No estimate of timing noise is given (see §5 below). |
| Experts are not ceilings | **Good.** The expert measurement condition is disclosed, and the consequence for gate S6 is named. |
| Recall parse failures | **Good.** Sonnet's failure is now named explicitly, and the floor is noted. |

## 5. What the PI needs that is missing

1. **Tension between recall and the one clear separation.** P5 is called both "the task most exposed to recall" and the only task that separates models, and the recommendation is to keep it. The PI should be told directly that the P5 Haiku gap may partly reflect what each model recalls rather than how it optimizes. Two related gaps:
   - Haiku's recall ≈ 72–82% of its session score; Sonnet's ≈ 77%.
   - P5 recall was not measured under the screening timing conditions.
2. **A timing-noise estimate.** Without re-timing a fixed kernel several times under the same concurrent load, session-to-session spread cannot be separated from measurement spread. This matters most for P6 and P7-closed, where the gaps are 0.3–0.6×.
3. **The P5 `tight` regime.** It caps every model at about 3.0–6.0, and the larger models are not separated from Haiku there. This is as informative as decay_r1.
4. **Whether the P7 design claim survived screening.** §8 says the textbook recipe "loses in three" regimes. In screening, wide_r1 (an R=1 regime) gives 2.2–3.7× for most sessions. A short reconciliation is needed: either the recipe-losing regimes are chain/mesh/something else, or the design claim needs revisiting.
5. **Fix the money arithmetic** before the PI budgets the recommended rescreen. Also give a cost estimate for that rescreen: 5+ sessions per cell, 60–80 steps, a quiet machine, one session at a time. At about $2.5 per Opus session for 40 steps, that is not small against $125 remaining and an expiring key.

## Summary

This is a substantial improvement.
- The tables are accurate.
- Imputation, the meaning of a "median" at n=2, version non-comparability, step saturation and recall parsing are all disclosed.
- The headline conclusions are hedged to match n = 2–3.
- The recommendation correctly makes quiet-machine timing and larger n preconditions for any separation claim.

The remaining problems are fixable sentence edits, but some are factual:
- "Opus highest in both sessions" is false for two of three regimes.
- The P5 "5-6 / 8.5-12" description omits the `tight` regime, which contradicts it.
- "All three pipelined" conflicts with having read one kernel.
- Two expert or rewrite numbers are uncited.
- The money total does not add up.
- "Lower bounds" and "prepares anyway" should be softened.

With these corrected, the section meets the bar for honest pilot conclusions.

SCORE: 7/10