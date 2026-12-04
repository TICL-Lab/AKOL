# Review of STATUS.md §8: screening tables and "What follows"

## 1. Do the numbers match the raw data?

**Screening tables: all correct.**
- I checked all 27 medians in the three tables, the screen3 per-session values, the session counts (27/18/6) and the costs ($28.87, $20.83, $6.66). Rounding is consistent.
- The expert reference of 2.69 is correct.

**Recall bullet: two factual errors.**

| Claim | Raw data | Verdict |
|---|---|---|
| Haiku and Sonnet reached "2.7–4.9 on P5" | Haiku 3.47 (old), 2.68 (new); Sonnet 4.86 (old). Sonnet on new P5 is a **parse failure**. | Range is right, but it implies four results where there are three. |
| "0.8–1.7 on P6" | Haiku 1.19, 1.00; Sonnet 1.66, 1.13 | **Wrong.** The recall score is floored at 1, so 0.8 cannot occur. The range is 1.0–1.7. |
| "Sonnet reached 2.8–4.3 on the P7 versions with chained solves" | screen2 3.35; screen3 1.23. Old P7 was incorrect (1.0). | **Wrong.** There is one value (3.35), not a 2.8–4.3 range. On the closed version, which is also chained, Sonnet recall is 1.23. |
| Opus parse failures "in 6 of 7 calls" | Old P5, old P6, s2 P5, s2 P6, s2 P7, s3 P7 failed; only old P7 parsed. | Correct. |

## 2. Do the conclusions follow, given n = 2–3 per cell?

**P5 separates Haiku from the larger models: supported, with appropriate hedging.**
- Haiku's best session is 5.29. The lowest successful Sonnet or Opus session is 6.09.
- The only overlap comes from one Sonnet session with zero correct submissions, counted as 1.0.
- "Sonnet and Opus are not separated" is also correct.

**P6 "separates weakly": generous.**
- On the fixed version the claim is Haiku 2.12/1.96 against Sonnet 2.67/2.73 and Opus 3.26/2.55. That is two sessions per cell, under concurrent timing.
- §8 says only the wording changed in P6. So the two P6 screens are essentially the same task and should be pooled (n=5 per model):

| Model | Pooled values | Median | Range |
|---|---|---|---|
| Haiku | 1.87, 2.94, 2.96, 2.12, 1.96 | 2.12 | 1.87–2.96 |
| Sonnet | 3.69, 1.74, 3.27, 2.67, 2.73 | 2.73 | 1.74–3.69 |
| Opus | 2.56, 2.95, 3.00, 3.26, 2.55 | 2.95 | 2.55–3.26 |

- The ranges overlap heavily. The honest reading is "no reliable separation; at most a hint that Haiku is lower."

**P7 "is the most informative task": overclaim.**
- **Old version.** "Haiku < Sonnet < Opus with small gaps" rests on overlapping sets: Haiku 0.75–1.09, Sonnet 0.95–1.14, Opus 1.12–1.31. Every value is near 1, which is the starter speed.
- **Screen2 (with the hole).** No Sonnet/Opus order: medians 6.0 vs 5.8.
- **Screen3 (hole closed).** "Opus ahead (1.96 against about 1.35)" is driven by imputation:
  - Sonnet's 1.35 is the mean of 1.70 and an imputed 1.0 for a failed session.
  - Comparing successful sessions only, Sonnet 1.70 vs Opus 1.79/2.14 is a small gap at n=1–2.
  - The Haiku comparison (1.54/1.17) is somewhat better supported, but still n=2.
- **Task stability.** The task has had three versions, each screened once. The final version has six sessions, one of them a total failure.
- What can honestly be said: "promising, not yet characterized." It cannot yet be called the most informative task.

**"All three models found an optimization our expert had missed."**
- The screen2 scores support "beat the expert": every P7 session scored 3.11–6.79 against an expert 2.32.
- The mechanism (pipelining) cannot be verified from this data. It presumably comes from transcripts, which should be cited.

**"Experts are not ceilings on P5 and P6": supported.**
- On new P5, Sonnet scored 6.09/8.33 and Opus 7.09/6.59, against an expert 5.85.
- On P6, Opus reached 3.26 and Sonnet ~2.7, against an expert 2.68.
- However, the expert numbers were measured while authoring, on a loaded machine, not under the screening condition. "Matched" on P6 is within plausible noise.

**"Recall is a real concern" on P7: not supported.**
- On the closed version (the one going forward), the only parsed recall is 1.23 for Sonnet and 1.0 for Haiku.
- The concern applied to the version with the hole, which has been retired.

**P5 recall concern: understated.**
- Recall on P5 is substantial relative to full sessions. Haiku recalled 3.47 against session medians of 4.2 (old) and 3.7 (new). This deserves an explicit sentence.

## 3. Sample size and measurement condition

**Stated:** sessions per cell, 40 steps, concurrent runs on one laptop, and that the metric is the median of the geomean.

**Not stated:**
- **Failure imputation.** Failed sessions are counted as 1.0. This affects Sonnet's old P5 (1.0) and Sonnet's screen3 P7. The screen3 table shows "no correct submission" but silently includes 1.0 in the median.
- **"Median" of two values is a mean.** This should be said. Ranges are more honest than medians at this n.
- **Recall is n=1 per cell.**
- **Different scores for recall and sessions.** The recall score is floored at 1; the session geomean is not (values <1 appear). The bullet compares the two without saying so.
- **Regime counts changed between versions.** Old P5 had 4 regimes and new P5 has 5; old P7 had 4 and screen2/3 have 5. Geomeans are therefore not comparable across versions, even in spirit.

## 4. Caveats

| Caveat | Handling |
|---|---|
| Task versions changed | **Good.** Kept in separate tables and labelled. |
| Concurrent timing noise | **Good.** Stated twice. |
| Experts not ceilings | **Good.** Stated, including the consequence for gate S6. It should add that experts were timed under different conditions. |
| Recall parse failures | **Partly honest.** Opus is flagged correctly. But Sonnet's screen2 P5 recall is also a parse failure, and it is silently absorbed into the "2.7–4.9" range. So parse failure is not Opus-only, and the recall harness problem is broader than stated. |

## 5. What the PI needs that is missing

**1. Per-regime findings.** These are the point of the regime design and are absent from the summary.

**2. P6 clustered regime unsolved.** No session meaningfully solves P6's hard regime:
- Every P6 session's minimum regime is 0.90–1.59.
- This is either the intended "regime decision" working or a sign the regime is unreachable. Either way it matters.

**3. P7 regime pattern.** In screen3, every successful session is below 1.0 in at least one regime (min 0.79–0.95). That is the "recipe loses in some regime" signal the design wanted. It is the strongest evidence for P7, and it is not mentioned.

**4. P5 regression below starter.** One new-P5 Haiku session has a regime at 0.87, below the starter.

**5. Ranges or per-session values for screen1/screen2.** These should replace bare medians, or at least accompany them.

**6. Failure and validity counts per cell.** For example, Sonnet had zero correct submissions twice (old P5, screen3 P7).

**7. Step-budget saturation.** Many sessions hit 40 steps, especially Opus. Scores may be budget-bound, which affects interpretation of the model ordering.

**8. A decision recommendation.**
- Which tasks are go/no-go.
- What sample size is needed before calling separations.
- Whether the quiet-machine re-measure should precede any of these claims, not just P5's S2 margin.

**9. Cost reconciliation.** Screening totals $56.35, but §8 says "trials about $146". This is presumably the signal test plus screening, but it should be broken down.

## Summary

The tables are accurate and the structure (versions kept separate, noise flagged) is sound.

Two problems weigh against it:
- **The recall bullet contains two numerical errors.** One is impossible under the scoring rule (0.8); the other invents a range (2.8–4.3) from a single value. It also draws a concern from a retired task version.
- **The P7 conclusions are overclaimed.** "Most informative" and "Opus ahead" rest on n=2 and an imputed failure.

Pooling P6 would weaken its claim further. The regime-level evidence, which is what the design is about, is missing.

With the recall bullet corrected, imputation disclosed, the P7 claims softened and ranges added, this would reach 7.

SCORE: 5/10