# Review of the screen 4 conclusions (P5 and P7 rescreen)

I recomputed everything checkable from screening_screen4.txt. The documents have absorbed most of the earlier review: the step range, the STATUS P5 and P7 bullets, the money figures, the OVERVIEW heading and recall range, the multiple-comparison wording, and the cut-off account. A few stale passages and one recurring overclaim remain.

## 1. Screen 4 numbers against the raw data

**Everything checkable matches:**
- **Tables 4.1–4.3:** all 24 rows match the raw file (steps, cost, submissions, regimes, geomean and minimum).
- **Medians:** 4.04, 5.77, 7.14, 1.09, 2.00 and 2.00 are correct (half-up rounding of 4.045, 5.765, 7.135 and 1.995).
- **Cost:** the sessions sum to $46.65, against $46.64 stated. That is rounding.
- **Step range:** 30–60 is correct. 3 of 16 Sonnet/Opus sessions reached 60 (Opus P5 sessions 1 and 2, Sonnet P5 session 4).
- **STATUS "mostly 52–60":** 15 of 16 sessions fall in that range; the exception is Sonnet P5 session 2 at 41.
- **decay_r1 ranges:** Opus 3.71–5.05; Haiku 3.92, otherwise 1.38–1.88; Sonnet 3.78 and 4.15, otherwise 1.62–1.67. All correct.
- **P7 values:**
  - mesh and chain span 0.75–1.94, with 14 of 24 values in 0.9–1.3. "Mostly" is borderline but acceptable.
  - Haiku wide_r1 spans 0.69–1.02.
  - Every session is below the expert's 2.69 (maximum 2.21).
- **"About 30% of the Opus–Haiku gap" (log scale):** this is 29.6% using per-regime medians and 25.8% using per-regime mean logs. "About 25–30%" would be more exact; the claim is acceptable.
- **The other per-regime ratios** are fine: decay ≈1.6–1.7×, uniform ≈2.3×, loud ≈2.1–2.3×, tight ≈0.9–1.0.

**Not verifiable from what I was given:**
- **Regime column order.** The raw output has no column names, so the mapping to wide/hubs/mesh/chain/wide_r1 and decay…decay_r1 rests on `analyze_screen.py`. This is still unconfirmed.
- **"Haiku session 3 submitted the starter unchanged (0 lines changed)."** Its regimes (0.99–1.03) are consistent with this, but the claim comes from code features I cannot see.

## 2. Do the conclusions follow?

**The p-values are correct:**
- Complete separation at 4 vs 4 gives 2/70 = 0.029.
- Sonnet vs Opus on P5 has U = 2, giving 8/70 = 0.114.
- Sonnet vs Haiku on P5 has U = 2, giving 0.114.
- On P7, Sonnet's minimum (1.78) and Opus's minimum (1.90) both exceed Haiku's maximum (1.37), so p = 0.029 each.
- Sonnet vs Opus on P7 has U = 8 of 16, so p = 1. "Not separated" is right; TABLES' "level" slightly over-reads a null.
- The minimum attainable p-value and the Bonferroni/Holm threshold of 0.0083 are stated correctly.
- At 5 vs 5, complete separation gives 0.0079, which just clears 0.0083. Saying so would justify the "≥5 sessions" recommendation concretely.

**Remaining overclaims:**

1. **"Most of the gap in screen 2" is wrong.** It appears in the TABLES screen-2 conclusions, the TABLES overall conclusions and OVERVIEW. Recomputing screen 2 from Table 2.2 (mean log per regime, Opus minus Haiku):

   | Regime | Log gap |
   |---|---|
   | decay_r1 | 1.27 |
   | decay | 0.58 |
   | uniform | 0.62 |
   | loud | 0.73 |
   | tight | −0.17 |

   decay_r1 is therefore about 42% of the total, the largest single share but not the majority. Write "the largest single contributor (~40%)".

2. **"Predicted in advance" needs a document trail.** The P5 Opus > Haiku claim is called the comparison predicted in advance. Nothing I was given records it as the pre-specified primary test before screen 4; the STATUS recommendation does not name it. Either cite the dated plan or call it "consistent with screens 1–2".

3. **"Opus recall cannot be measured yet" (TABLES)** is slightly too strong. Table R.1 shows one correct Opus recall (P7, 02:34, 1.22) and one wrong one (P7, 14:29). Better: "mostly cannot be measured; on P5 never".

The screen-4 interpretive hedges are otherwise sound:
- "Exploratory" for P7.
- "Not reproduced" rather than "refuted" for the screen-3 Opus lead.
- The chain value of 1.94 flagged as a single measurement.
- "Read from speedups, not the code."

## 3. Do the three documents agree?

The screen-4 statements now agree across all three documents. Several older passages in STATUS §8 still conflict with screen 4.

**STATUS "Per regime" bullets:**
- The P7 (closed) bullet says "every successful session is below the starter in chain (0.79–0.95)… no model found the per-regime choice." That is screen 3 only, and it is unlabelled. Screen 4 contradicts it: Sonnet scored 1.15 twice and Opus 1.94.
- The P5 bullet ("Haiku… prepares anyway, and once ends slower than the starter") is screen-2 data, also unlabelled. In screen 4, Haiku's decay_r1 is 1.38–3.92, never below the starter.
- **Fix:** label both bullets by screen and add the screen-4 picture.

**STATUS recall:**
- "6 of 7 Opus recall calls" is stale. Table R.1 now shows 7 of 9 cut off, 1 correct and 1 wrong.
- The P5 recall list omits the 14:xx results (Haiku 3.24, Sonnet 3.48).

**STATUS screening preamble:** it still says "40 agent steps per session" and "2–3 sessions per cell".

**OVERVIEW:** the opening line of "Results so far" ("51 sessions… 2–3 sessions per model") predates the rescreen. The total is 75 sessions.

**Step-limit framing differs:**
- TABLES says the budget is "less of a limit".
- STATUS still recommends "consider 60–80 steps" and only counts 40-step screens.
- With 13 of 16 sessions ending at 52–59, both readings are defensible. Pick one.

## 4. Are the caveats stated honestly?

- **Concurrency:** stated in all three documents, including the independence assumption of the test. It is still unsized. The scheduling should also be described: if each concurrent triple was one session per model, load was balanced across models; if not, it was not.
- **Multiple comparisons:** now stated honestly and precisely. This is good.
- **Step budget:** stated, with the consistency caveat from section 3.
- **Task versions:** stated, including the pooling caveat in "every screen".
- **Experts:** "not ceilings" and "timed under different load" are both stated.
- **Haiku P7 session 3** (starter resubmitted) is correctly disclosed. Note that it pulls the Haiku P7 median toward 1.0. The separation would survive without it, since 0.94 is Haiku's lowest value regardless.

## 5. What the PI still needs

1. **Serial quiet-machine re-timing** of all 24 final kernels ($0 API cost), to separate timing noise from agent variance. This matters most for P7.
2. **Confirmation of the regime-column mapping** in `analyze_screen.py`.
3. **Code reads of the final P5 kernels.** Do they branch on R or compressibility? Why is Sonnet session 3 flat at 4.0–4.7? Also confirm the Haiku P7 session 3 "0 lines" claim.
4. **A pre-registered primary comparison per task for the next run**, at ≥5 (preferably 6) sessions per cell, serial, with the schedule documented.
5. **Fixes to the stale passages:**
   - STATUS per-regime bullets, labelled by screen and updated with screen 4;
   - STATUS recall counts;
   - STATUS preamble (steps and sessions per cell);
   - OVERVIEW session count;
   - "most of the gap" → "~40%" in three places.
6. **Still open:** recall parser/streaming for Opus, and expert re-measurement under screening conditions.

## Overall

The screen-4 numbers and p-values are fully correct, and the main caveats (multiple comparisons, exploratory status, concurrency) are now stated plainly. What remains:
- the screen-2 "most of the gap" overclaim, which persists in three places;
- an undocumented "predicted in advance";
- stale, unlabelled screen-2/3 passages in STATUS that contradict screen 4.

These are minor fixes, about an hour's work.

SCORE: 7/10