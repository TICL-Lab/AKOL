**Verdict.** The question, the method and the hedging are clear. A newcomer can follow what was asked and what was found. The main weaknesses are a headline that the authors' own breakdown undercuts, one self-contradicting sentence, and several undefined codes.

**(1) Clarity.** The question (can agents speed up kernels, and does language matter) is clear, and the language question is honestly marked untested. The findings and their reach are stated, though finding 2 is worded more strongly than its evidence (see items 1 and 3).

**(2) Terms.** Mostly defined where used. Gaps are listed below.

**(3) Agreement.** The core numbers match across the three files: 75 sessions (27+18+6+24), p = 0.029, 14 of 24, recall ranges and screen counts. Exceptions are items 4, 5 and 7.

**Problems, most important first**

1. **"The models differ mainly in judgment"** (all three files). RESULTS §3 attributes only 26% of the screen-4 Opus–Haiku gap on P5 to the single-product regime. 54% comes from the all-small and few-large regimes, where the visible difference is SIMD code quality. *Rewrite:* "The models differ in judgment as well as code quality; on P5, the skip-compression decision explains about a quarter of the Opus–Haiku gap."

2. **"Model size does not help so far: … Haiku was below both"** (RESULTS §2.4). The sentence contradicts itself. *Rewrite:* "Beyond Sonnet, size does not help: Sonnet and Opus were level, Haiku below both."

3. **"Larger models did this more often"** (README, RESULTS). This rests on 4/2/1 of 4 kernels on one regime of one task. *Rewrite:* "In one P5 regime, 4/4 Opus, 2/4 Sonnet and 1/4 Haiku kernels made the check (12 sessions, unreplicated)."

4. **"with median speedups of 5–8×"** (RESULTS §2.1). These are harness scores, which are floored at 1. This breaks the README's own rule "Quote regime scores, not harness scores". The sentence also says "of tasks", where OVERVIEW says "of twins". *Rewrite:* "correct on 83–100% of twin tasks; median harness scores (floored at 1) 5.4–7.9×."

5. **"six comparisons were made … three model pairs on two tasks"** (RESULTS §3, OVERVIEW). P6 pairs were also compared (p = 0.333), as were earlier screens. *Rewrite:* "screen-4 comparisons: three pairs × two tasks (P5, P7); P6 and earlier-screen comparisons are additional and uncorrected."

6. **"Sonnet gets about 0.7 of the expert's gain … P5 therefore fails the recall gate (S3)."** "S3" is undefined. The gate also depends on the expert fraction, which §4 says "cannot be used yet". *Rewrite:* "fails the recall acceptance rule (Sonnet's single call reaches ~0.7 of the expert's gain); since expert times are unreliable, this verdict is provisional."

7. **"Every model noticed the change and adapted"** (RESULTS §2.2). OVERVIEW reports 83–100% correct, so not every case. *Rewrite:* "Models adapted to the stated change in most sessions (83–100% correct)."

8. **"plus 4 Fable sessions"** (OVERVIEW). "Fable" is never defined. Other bare codes need glosses too: "L1 to L4", "Q1–Q3", OPEN_WORK item numbers, and "harness copies". *Rewrite:* "plus 4 sessions with Fable, [what it is]."

9. **"At 60 steps, most finished on their own (12 of 16 ended at 52–59 steps)."** The sentence does not say which models the 16 are. Ending at 52–59 of 60 steps is also weak evidence of finishing "on their own". *Rewrite:* "Of the 16 Opus and Sonnet sessions at 60 steps, 12 stopped before the limit (at steps 52–59)."

10. **"in screen 4, the all-small and few-large regimes carry about as much as the single-product one (28%, 26% and 26%) … all-large (2%)."** These shares sum to 82%. The decaying regime's share is missing, and the order of the percentages is ambiguous. *Rewrite:* list all five regimes explicitly by name, with shares that sum to 100%.

SCORE: 7/10