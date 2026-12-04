> **Archived record.** The current harness is described in `../harness/README.md`; open defects are listed there under "Known open defects".

# Fix history of the v2 harness

This file is the record of each fix made to the harness after the
independent reviews. The review reports are in
[`../reviews/`](../reviews/) (their index is
[`../reviews/README.md`](../reviews/README.md)). Fixes are listed in
the order they were made, and each one says what changed for the agent. The
current behaviour is described in [harness/README.md](../harness/README.md) and
[MEASUREMENTS.md](../harness/MEASUREMENTS.md); this file only says how it got there.

All reviews took place on 3-4 Dec 2026, so most dates below say 4 Dec. Two
reviewers took part: Claude Opus 5.5 and Astra (an OpenAI GPT model run
through the Codex CLI). Review numbers such as "#5" or "C1" are the numbers used in
the review report named in the same item. The reasoning behind v2 as a whole
is in [`../CHANGES.md`](../CHANGES.md).

| Order | Review report | Section here |
| --- | --- | --- |
| 1 | `harness_review_astra.md` (first audit) | item 5; defects "First Astra audit" |
| 2 | P5-P7 builders' gaps (no report file) | item 6; defects "P5-P7 harness round" |
| 3 | `review_overnight_harness_1.md` (round 2, Opus) | item 7; defects "Overnight review 1" |
| 4 | `review_overnight_harness_astra.md` (round 2, Astra) | item 8; defects "Overnight Astra review" |
| 5 | `review_overnight_harness_2.md` (round 3, Opus) | item 9; defects "Overnight review 2" |
| 6 | `review_overnight_harness_astra2.md` (round 3, Astra) | item 10; defects "Second Astra review" |

Items 1-4 below came before these reviews were itemized (output limits and
the measurement extension). Fixes for the first Claude audit
(`harness_review_claude.md`) are not itemized in this file.

## 1. Agent-visible changes, in order

1. **Per-reply output limit raised from 8192 to 32000 tokens** for all
   models (`Budgets.max_output_tokens` and `akol trial --max-output-tokens`
   default). Why: Sonnet sessions failed when the model wrote a whole file in
   one bash call and hit 8192 (finish_reason `length` three times, then
   RepeatedFormatError). Fable spent all 8192 on thinking.
2. **Format-error message.** When the reply was cut off (finish_reason
   `length`), the message now starts with: "Your reply was cut off at the
   output limit (max_tokens) before its tool call was complete. Split the
   work into smaller commands (for example, write a long file in several
   parts)." Other format errors get the same text as before.
3. **Compaction strips thinking from the kept turns** (changed again 4 Dec,
   below). The kept turns
   (`KEEP_RECENT_TURNS` = 3) are sent without their thinking blocks
   (`thinking_blocks`, `reasoning_content`, `provider_specific_fields`, and
   thinking content blocks). After compaction their signatures no longer
   verified, and the provider rejected the request ("Invalid `signature` in
   `thinking` block"), which ended a Fable trial. The model therefore no
   longer sees its own earlier thinking for those three turns. trajectory.json
   still keeps them, and the compaction event records how many messages were
   stripped.
   **4 Dec (review overnight 2, #5):** stripping the newest kept turn breaks
   the provider's other rule (a request that continues a tool loop must end
   in an assistant turn that starts with its thinking), and keeping it breaks
   the first (its block is bound to the removed turns). So for a model whose
   newest kept turn carries thinking, the kept turns are no longer replayed
   as tool turns: they are appended, as text (each command after `$`, its
   output, the reply text; nothing cut), to the summary message, after the
   line "[Your most recent turns follow as text: each command you ran (after
   $), its output, and your reply text.]". The next request then starts a new
   turn. A model without thinking keeps the old behaviour (kept turns
   verbatim). Event field `kept_turns_as_text`.
4. **`./bench run` and `./bench submit` take longer in real time** (extra
   workloads, the baseline on the hidden cases, the determinism repeats). The
   feedback text, the caps and the score are unchanged. The judge's share of
   the extra time is left out of the wall-time safety stop (since 4 Dec not
   the candidate's own call seconds in it, item 9). The bench command still runs under
   the 15-minute command timeout.

5. **Review fixes of 4 Dec (harness_review_astra.md).**
   - The timed interval now ends after a confirmed stop of the child and the
     slice readback, and the overhead subtracted is measured through the same
     path. Times in the feedback (`time`, `baseline`, `speedup`) therefore
     include slightly different constant costs than before; a kernel whose
     output was finished only after `done` is now wrong instead of correct.
   - The slice starts now reach the last legal start, so the random slice
     picks (stream `slices`) differ from before for the same seed.
   - Compaction fires on an estimate that includes the new tool output
     (last prompt tokens + new text at 3 characters per token), so it can
     fire one step earlier than before when a command printed a lot.
   - After a compaction the dollar and wall-time stops are checked again
     before the next model call; a trial can now end with `cost_stop` one
     step earlier than before.
   - After a failed API call (no reply) the step count that `./bench status`
     reports is rolled back to the steps actually used.
   - `./bench check` waits for the machine lock while another evaluation is
     timed (it can take longer in real time; the wait is excluded from the
     wall-time stop). Its output text is unchanged.
   - A run or submit that is refused (snapshot error) is now answered after
     the agent's processes were frozen and thawed; the text is unchanged.
   Unchanged: the feedback text and its fields, the caps, the score rule,
   `correct` on any kernel that finishes its work before `done`.

6. **Oracle check hook and scored regimes (4 Dec, builders' gaps of P5-P7).**
   For every task without `scored_regimes` and without an oracle `check`
   (gs3d, spmv, p1*, p3*, p5t/p5n, p7t/p7n) nothing the agent sees changes:
   prompt, feedback text, score and verdicts are byte-identical. For the
   three new tasks:
   - **Prompt, "# Score" section (p5-mpspmv, p6-deposit, p7-sptrsv).** The
     single-speedup paragraph is replaced by: each run and submit times the
     code on k hidden input regimes (k = 4, 5, 4 at the time; each task.yaml now
     lists four regimes besides regime 1, so k = 5 for all three), the feedback lists the
     speedup per regime as "regime 1" to "regime k" in a fixed order, a
     submission is correct only if correct in every regime, and its score is
     the geometric mean over regimes of the raw speedups, floored at 1.0 as
     a whole (the 4 Dec text, item 7; the 4 Dec text said the geometric
     mean of max(1, speedup) per regime). What the regimes are
     is not said (`prompt.REGIME_SCORE`; the template now has a
     `{score_rule}` slot, filled with the old text for every other task).
   - **Feedback of `run` and `submit` (same three tasks).** The time line is
     labelled `time (regime 1): ...` (it is the scored call, as before);
     then `timed on k input regimes (correct in every regime: yes|no):`, one
     line per regime (`regime j: speedup 1.234x`, with `(incorrect output)`,
     `candidate process crashed|timeout|protocol`, or `not timed`), and
     `geometric mean speedup over regimes: 1.234x` (raw speedups; from 4 Dec followed by `   lowest regime: 0.987x`, item 7). No regime
     name, size, distribution or parameter is shown. `score of this
     submission` and `./bench status`'s best score use the regime score.
   - **Score rule (same three tasks).** As of 4 Dec (item 7): max(1,
     geometric mean over regimes of the RAW speedups), 1.0 unless every
     regime is correct (`scoring.regime_score`); the 4 Dec rule floored each
     regime at 1 first. Previously the speedup of the one timed call. The
     final batch scores the same way.
   - **Correctness rule.** p5-mpspmv is now judged by its oracle's `check`
     (the bound for every x from the exported matrix, the chain rebuilt from
     the candidate's own outputs), as its spec already said; before, the
     judge would have applied rtol 1e-12, under which only float64 storage
     passed. p6-deposit is judged by the card's per-cell rule
     |d_c| <= 2e-14 + (m_c+16) 2^-52 S_c (`oracle.check`), still bit for bit
     on the exact family, instead of rtol 1e-11 / atol 1e-9. This is
     stricter on cells with few, small contributions, looser on none of the
     must-pass orders (tests). p7-sptrsv keeps rtol/atol.
     (Later note: `tasks/p7-sptrsv/oracle.py` now defines its own `check`,
     which applies the tolerance to each step with the right-hand side
     rebuilt from the candidate's previous output.)
   - **p6-deposit spec.md.** The precision sentence now states the per-cell
     rule above instead of "relative tolerance 1e-11 and absolute tolerance
     1e-9". The last requirement now says that scratch memory may be kept
     from one call to the next but results may not, and that the judge gives
     different inputs to every call, including calls of the same size.
   - **Real time per `run`/`submit`** grows (every scored regime is timed at
     the call's repetition count); see the table in MEASUREMENTS.md, section
     3. It is judged time, so it is not excluded from the wall-time stop.

7. **Second review fixes (4 Dec, `../reviews/review_overnight_harness_1.md`, and
   earlier open #7, #8, #11).**
   - **Request time limit (all tasks).** A `run` or `submit` is answered
     within about 14.5 minutes: waiting for the machine lock and evaluating
     take at most 780 s together, and the evaluation itself at most 600 s.
     A wait of more than 720 s, or a wait so long that the rest of the
     780 s does not suffice, gives `JUDGE ERROR ...` (nothing used up; a
     `./bench check` waits at most 720 s too and its build shares the rest). When the candidate's code has not
     finished the scored part by then, the remaining parts are not run, the
     feedback ends with `evaluation stopped: the judge's time limit for one
     request (600 s) was reached before every part was judged` and, for a
     submit, `score of this submission: 1.000 (incomplete: counts as the
     baseline)`; a regime cut off this way shows as `regime j: not timed (the
     judge's time limit for one request was reached)`. The submission is
     not correct and is used up. Before, such a request could outlive the
     bench command (killed at 15 minutes) and count unseen. (Since 4 Dec,
     review Astra 2, #2, the judge's own work no longer counts against the
     600 s and is bounded by one reply deadline; see item 10.)
   - **bench client.** `bench_client.py` (the workspace's `./bench`) now has
     a socket timeout of 880 s (`TIMEOUT_SECONDS`) and then prints `bench:
     cannot reach the judge: timed out`. Its other text is unchanged.
   - **p7t-spmv and spmv correctness rule.** A value outside rtol 1e-9 /
     atol 1e-12 is now also accepted when it is within what a float64 sum
     in another order can change (p7t: `3 n u S` per row, `S = sum
     |val x|`, u = 2^-53; spmv: `2 (steps + 1) (n + 2) u S` per row of the
     last update, S including `beta |b|`). The specs (`spec.md`, Precision
     line) say so. This only admits more: everything the old rule accepted
     passes. The serial starter's own order on a cancelling row (31 x 1000,
     1.9e-12, 31 x -1000) failed before and passes now. p7n-satrows keeps
     the plain tolerance (its order is fixed by the spec).
   - **Fixed cells (gs3d and any task with fixed cells).** `-0.0` where the
     reference has `+0.0` is now wrong (bitwise rule, as the spec says);
     before it passed. The starters write the fixed cells by copying, so
     they are unaffected.
   - **Oracle hook that raises** on the candidate's output: now a wrong
     output (a hidden case fails, or a timed repetition is incorrect) instead
     of `JUDGE ERROR` (which used nothing up). Only p5-mpspmv and p6-deposit
     (and now p7t-spmv, spmv) have hooks.
   - **SOL fraction of p5t-pairfields and p5n-twosided** is 50/38 = 1.32x
     larger than before for the same time: sqrt and division now count 4
     flop-equivalents each (design 4.3), so the flop formula is `50 * I * J`
     instead of `38 * I * J`. **The machine file must be regenerated**
     (`akol calibrate`): the calibration loops changed (every credited copy
     and sweep is now observable), so `flops_per_second` and
     `bytes_per_second`, and every task's SOL fraction, change once
     `machines/<host>.json` is rewritten. Until then the old file is used.
   - **Regime score (p5-mpspmv, p6-deposit, p7-sptrsv; task review X1).**
     The score is now max(1, geometric mean over regimes of the raw
     speedups): a regime slower than the starter lowers it (before, each
     regime counted at least 1.0). The trial-level floor stays: a score is
     never below the starter's 1.0. Prompt "# Score" text
     (`prompt.REGIME_SCORE`) now says: the score is the geometric mean over
     regimes of the speedups, so a regime slower than the starter lowers
     it; the feedback shows the lowest regime's speedup too; a score below
     1.0 counts as 1.0 (the starter's). Feedback: the regime block's last
     line is now `geometric mean speedup over regimes: 1.234x   lowest
     regime: 0.987x`. The in-session best, `./bench status`, the progress
     incumbent (the session's current best submission) and the final batch
     all use the new score.
   - **Exact-arithmetic family: nondeterminism fails ([`../problems/PROBLEM_SET.md`](../problems/PROBLEM_SET.md) §4.5).**
     When a hidden case is on a task's exact family, the judge calls the
     candidate once more on the same inputs; output that is not bit for bit
     the same fails the case (`hidden[i].error` = `nondeterministic`,
     `hidden[i].exact_family_repeat`), so the submission is incorrect and
     the feedback lists that case as failed. The flag: an oracle function
     `exact_family(case) -> bool`, or else `details["exact_family"]` from
     the oracle's `check` (p6-deposit's hook already reports it).
     Elsewhere determinism stays logged only.
   - **Output poisoning by type (task review 2, C1).** Every output buffer
     was already poisoned before every candidate call (warmup and each timed
     call, every repetition included), but only with NaN, which fails on an
     integer output (a judge error). Floats still get NaN; any other type
     now gets fresh random bits for each call. Nothing changes for the
     current float-only tasks. The oracle check already ran outside the
     timed interval (after the child is stopped and the outputs copied);
     a test now holds that (C4).
   Unchanged: the caps, the prompt outside the regime tasks, and the
   feedback text of every request that finishes within the limit (apart
   from the SOL value and the regime lines above).

8. **Astra's review of the working copy of the harness (4 Dec, `../reviews/review_overnight_harness_astra.md`,
   section 2, items 1-8).**
   - **A broken oracle rule on a hidden case (all tasks with a `check`).**
     When the candidate fails a hidden case, the judge now runs the starter
     on the same inputs; if the oracle rejects the starter too (or its
     check raises on the starter's output), the request is `JUDGE ERROR
     ...` and uses no run or submission. Before, the agent lost the
     submission. A wrong answer the starter passes is unchanged.
   - **What the candidate's process sees.** Every manifest folder named in
     a `load` command now has a random 16-hex-digit name (before:
     `hidden0`, `timed`, `regime-<name>`, `workload-<name>`,
     `determinism...`). Scored regimes 2..k are timed in a random order per
     evaluation (`plan.regime_physical_order`, rows' `physical_position`);
     the feedback still lists them as regime 1..k in the fixed order. Each
     regime draws its inputs from its own stream, so its inputs no longer
     depend on where it ran. The agent's feedback text is unchanged.
   - **The interval starts before the wake-up.** Both the timed call and
     the subtracted empty round trip now read the clock before SIGCONT
     (before: after). Times grow by the cost of one signal (microseconds),
     the same for both programs and for the subtracted overhead.
   - **Verdicts after both calls.** In each repetition both programs are
     timed back to back and the oracle runs afterwards (before: between
     the two calls, seconds for p5's check).
   - **Exact family.** A hidden case passes only after the repeat call has
     finished (a repeat that crashes fails the case; before it could stay
     passed); an `exact_family` marker that raises is a judge error
     (before: the repeat was silently skipped).
   - **One deadline for the request.** Every wait of a candidate child
     (`load`, `warmup`, each of the 20 empty round trips, each call) ends
     at the request deadline, recomputed per wait; the build and the load
     check share one absolute deadline. A `./bench check` build now gets
     what is left of the 780 s budget after the lock wait (before: half of
     it each for build and load check). A judge error logs
     `lock_wait_seconds` and `excluded_seconds` (the whole request), and the
     runner leaves `excluded_seconds` out of the agent's wall time.
   - **Output poisoning (C1)** and the check outside the interval (C4):
     see item 7.
   Unchanged otherwise: the order of operations of the scored timing (error
   profiles are computed after both calls of a repetition, not between them),
   and the feedback function.

9. **Overnight review 2 fixes (4 Dec, `../reviews/review_overnight_harness_2.md`).**
   - **Exact family (p6-deposit and any task with the marker).** A passing
     hidden case is also run in a fresh candidate process (new scratch) on
     the same inputs; output differing in any bit from the hidden call fails
     the case (`nondeterministic`), as a same-process difference already
     did. A failure of that process fails the case. Feedback text unchanged;
     submits on such tasks take one process start and one call longer.
   - **Oracle hook contract.** A hook returning anything but a bool or a
     `(bool, dict)` tuple is now `JUDGE ERROR ...` (nothing used up); before,
     a list or dict was read as "correct". No shipped hook is affected.
   - **Measurement-only failures** (see section 2 below) no longer turn a
     scored evaluation into `JUDGE ERROR`; the agent now gets its feedback.
   - **Wall-time stop.** The candidate's own call seconds inside measurement
     blocks now count toward the active-time safety stop (before: excluded);
     a session can reach `wall_stop` slightly earlier.
   - **Compaction** (item 3).
   - **In-session best on ties.** Among correct submissions with the same
     score (several floored at 1.0), `./bench status`'s "best score so far
     (submission N)" names the one with the highest uncapped speedup (regime
     geometric mean for regime tasks), not the first. The score shown is
     unchanged.
   Unchanged: prompt, caps, score rule, feedback text of a normal request.

10. **Astra's second review (4 Dec, `../reviews/review_overnight_harness_astra2.md`,
    section 2, defects 1-5; §2.3; original #6).**
    - **The judge's own work no longer costs the agent (all tasks).** The
      seconds the judge spends on its own work in a run or submit (the
      starter's build and calls, reference generation, the oracle's check,
      re-running the starter on failed hidden cases) no longer count
      against the 600 s for the candidate's code: the candidate's limit
      moves later by that much. A whole request is answered within 860 s of
      its arrival. If the judge's own work is what leaves no time for the
      scored part, the agent gets `JUDGE ERROR ...` (nothing used up);
      before, the same request ended `evaluation stopped: ...` with
      `score of this submission: 1.000 (incomplete ...)` and used the
      submission, or (in the starter's validation) could run past the reply.
      A candidate slow enough to reach its own 600 s gets the same feedback
      as before.
    - **A failed candidate call after a wrong starter (all tasks).** When,
      in one timed repetition, the starter returned first and the candidate
      then timed out, crashed or broke the protocol, the starter's output is
      now checked first; if the oracle rejects it the request is `JUDGE
      ERROR ...` (nothing used up) instead of the candidate's failure. With a
      correct starter nothing changes.
    - **Where the scored call runs (p5-mpspmv, p6-deposit, p7-sptrsv).**
      Regime 1 (the scored call) is now timed at a random place among the
      scored regimes, not always first; the candidate's process sees the
      timed sizes in a different order from call to call. The feedback order
      is unchanged (regime 1..k). One feedback difference: if the candidate's
      process fails in a regime timed before the scored call, the feedback
      ends at `timed call failed: candidate process <crashed|timeout|protocol>`
      (the scored call was not reached), without the time line or the regime
      lines; before, the scored call always ran first, so its time line and
      the regime lines (`regime j: candidate process ...`) were shown.
    - **Evaluator files edited during a session (operators).** Builds use
      the track and runtime bytes the judge read when it started; an edit on
      disk no longer reaches a build. A session that saw such an edit is not
      eligible in the final batch. Nothing the agent sees changes.
    Unchanged: prompt, caps, score rule, the feedback text of every request
    that finishes within its time with a correct starter.

## 2. Earlier behaviour of recorded fields

These notes were part of the field descriptions in MEASUREMENTS.md. They say
how a field or rule worked before a fix, which matters when reading older
records. The MEASUREMENTS.md section is given first.

- **§1, oracle check details.** A hook that raises on the baseline's output
  is a judge error (review 2, #3). p7t-spmv and spmv gained hooks on 4 Dec.
- **§1, exact-family repeat.** Changed 4 Dec to add the fresh process
  (review overnight 2, #3): a same-process repeat alone could replay a
  remembered output.
- **§1, fixed cells.** The verdict compares 64-bit patterns, so -0.0 for
  +0.0 fails (review 2, #6).
- **§1, baseline validation of failed hidden cases** (Astra #1).
- **§1, measurement errors** (review overnight 2, #1; the reply-deadline
  limit on post-evaluation steps from review Astra 2, #2). Before, any of
  these steps turned a finished evaluation into a judge error.
- **§1, trial record in two steps** (review Astra 2, #4). Before, a raising
  extractor at trial end left no trial.json, so the final batch never saw the
  trial.
- **§2, determinism case.** The probe uses a fresh case at the last hidden
  case's sizes since review 2, #8. `repeat_vs_hidden_call` is the old check.
- **§2, `determinism.complete`** (Astra #6). Before, a failed new-process
  repeat counted as identical.
- **§3, timed interval.** The interval end changed (review #2). Overhead path
  and raw samples are from review #11; `plan.order` from review #5.
- **§3, stop latency** (review 2, #9).
- **§3, scored regimes.** 4 Dec, review Astra 2, §2.3: before, the scored
  call always ran first. Task review X1, 4 Dec: before, each regime was
  floored at 1 first, so a regime slower than the starter cost nothing.
- **§3, flags over every regime** (Astra #7).
- **§4, check queue wait.** `./bench check` waits for the lock since review
  #5.
- **§4, measurement-only time.** Review overnight 2: before, the whole
  measurement block was left out of the wall-time stop, so a kernel slow only
  at the measurement sizes widened the stop by up to minutes. Before 4 Dec the
  error profiles of the workload timings were counted twice (review 2, #5).
- **§4, request deadline.** 4 Dec (review Astra 2, #2): judge-owned work is
  counted apart and moves the candidate's deadline. Before, the starter kept
  its full timeout per step (the validation loop could add several), and
  judge work used up the candidate's 600 s. Final batch, A/A and recall have
  no deadline (review 2, #4).
- **§5, first correct version.** `seconds_from_start_to_verdict` (Astra #7).
- **§5, incumbent.** `incumbent_regime1_speedup` holds the old meaning of
  `incumbent_speedup` for regime tasks (review 2, #2).
- **§6, evaluator.** A final-batch job with `evaluator_changed_since_start`
  is a judge error (Astra #8). Session vs batch (4 Dec, review overnight 2,
  #2): before, trial.json hashed the disk at trial end. One judged input tree
  per backend (review Astra 2, #1, 4 Dec). A correct submission with no
  stored evaluator was let through before. Before, a trial with no correct
  submission was never compared.
- **Post-session, judge-error retries.** `execution_index` added 4 Dec
  (review 2, #9). Retries, rank-order walking and the session
  infrastructure failure came from review #4; per-job order from review #5.
- **Post-session, regimes in the final batch.** `trial_seconds_per_regime`
  (Astra #7): before, the faster of the two programs per regime, which
  implied a different program per regime and a score the trial did not get.
  Regime-1 values kept apart (review 2, #2).
- **Post-session, A/A across evaluations.** This was earlier open #11.
- **Post-session, trajectory.json allowlist** (review #6). judge_stderr.txt
  (review Astra 2, original #6): before, the raw stream went to the file and
  was redacted only after the judge exited. Key windows: before 4 Dec only
  the part after the last `-` was windowed (review 2, #1).

## 3. Defects found by each review: fixed and still open

The current list of open defects, one line each, is in
[harness/README.md](../harness/README.md#known-open-defects). This section keeps the detail, per
review, in review order.

### First Astra audit (`../reviews/harness_review_astra.md`)

Not fixed at the time of this review round. Numbers are the review's.

- **#7 (fixed 4 Dec)** p7t-spmv and spmv accept any summation order (oracle
  hooks). Limit: the spmv allowance over many steps is a rounding allowance
  that assumes the matrix does not amplify errors (rows of 2-norm 0.99), not
  a proof for every matrix; p7t's is a proof (2 gamma_n bound).
- **#8 (fixed 4 Dec)** Calibration loops observable, pair-5 weights fixed.
  `machines/*.json` has NOT been regenerated (run `akol calibrate` on each
  machine; it was not run here because tests must not overwrite it).
- **#9 Decision coder.** `post/code_trajectory.py` codes the final workspace,
  not the judged snapshots, accepts a comment-only edit as a fusion, and
  numbers steps differently from the runner.
- **#10 Disclosure arm.** The prompt builder has no treatment input and
  trial.json records no arm or note hash; sessions from this entry point were
  all run without the planned prompt note (no session received it).
- **#12 Saturated-row sampler** (`tasks/p7n-satrows`) reuses `tau` across
  repetitions, so later repetitions can leave the declared input domain
  (ratio 2.554 > 2.5 observed).
- **#13 Term checks.** Several tasks' term checks accept an insensitive
  input as evidence, miss the final-mean and interval-refresh terms (Lorenz
  pair), skip `gs3d`'s state check silently, compare fixed cells numerically
  instead of bitwise, and never mutate the `spmv` source alternation.
- **#15 GPU simulation.** `static-llm` reviews sources that fail `check`, may
  use the contestant as reviewer, records the reviewer's cost only after a
  successful parse and leaves it out of `study_spend`, and the prompt
  promises timing on these tracks. (Also: `judge_stderr.txt` is now redacted,
  but the reviewer's own logging inside the judge is not otherwise filtered.)
- **#16 Language-specific rules.** CUDA C++ rejects every CUB include
  (block-local primitives are allowed by the amendment); the Lorenz Triton
  starters finalize with a PyTorch op, unlike C++ and Julia.
- **#17 Acceptance tests.** K3 compares comments and diff length; the
  oracle comparator's `miss()` can drop a NaN and `reshape` hides a shape
  error; the conditioning test does not vary the summation order.

Limits of the fixes made here (numbers #2 and #5 of this review):

- **#5** The machine lock covers judge builds and evaluations of every
  trial, not the agent's own shell commands (a local compile or benchmark in
  trial B can still overlap a scored repetition of trial A). For scored
  data, run one live CPU trial per machine (README).
- **#2** On a `fetch` backend (GPU, not implemented) the child must run
  through `fetch`; the stop then comes after it, and `stable` is the check.

### P5-P7 harness round (4 Dec)

- **Prepare/apply split ([`../problems/PROBLEM_SET.md`](../problems/PROBLEM_SET.md) §4 item 1) is not implemented.** One
  timed call still contains any preprocessing (p5: choosing the stored
  matrix; p6: a sort or binning; p7: level analysis). How it would be added:
  (1) task.yaml gains `split: {prepare_inputs: [...], apply_inputs: [...],
  applications: [1, 20, 100]}` and the track's glue two entry points,
  `prepare(prepare inputs, handle scratch)` and `apply(handle, apply inputs,
  outputs)`; the starter's `prepare` may be empty. (2) The protocol gets two
  ops, `prepare` and `apply`, each timed through the same stopped-child path
  as `go` (overhead from the baseline child's `empty`), so one repetition is
  one prepare followed by R applies on fresh apply inputs, with every apply
  checked (the chain of p5 is rebuilt by the oracle from each output).
  (3) Each repetition draws a fresh prepare input (a new matrix or particle
  set), so nothing prepared can be reused across repetitions; scratch inside
  the child may persist, the handle's content must not be trusted across a
  new prepare (checked as now: new inputs per repetition). (4) Recorded per
  repetition: `prepare_seconds`, `apply_seconds[]`; per R in `applications`:
  the amortized time prepare/R + median apply, its speedup per regime, and
  the plain prepare and apply speedups. (5) Scoring: each regime names its R
  (P9: B uses R = 100, C uses R = 20); the regime's speedup is the ratio of
  amortized times at that R, and max(1, geometric mean over regimes of the
  raw speedups) stays the score. (6) For P5/P9 the exported representation is an output of
  `prepare`, checked once by the oracle hook (bound for every x), and every
  apply by the product check. Until then, P5's chain and P7/P6's in-call
  analysis are the stand-in, as their cards say.
- **p5's `oracle.check` returns a bare bool.** The hook accepts that, so the
  verdicts are right, but a live trial records no `check_details` for p5.
  The tests (authoring/judge_hook.py) wrap it to return
  `(ok, oracle.diagnose(...))`; the one-line change in tasks/p5-mpspmv/oracle.py
  (`return bool(found["ok"]), found`) was left to the task's author, because
  task files other than task.yaml keys were out of scope for this change.
  (Later note: this is now done; `tasks/p5-mpspmv/oracle.py` returns
  `bool(found["ok"]), found`.)
- **`akol termcheck` still uses rtol/atol**, not the oracle hook, to decide
  whether a perturbed term changes the output (p5, p6).
  (4 Dec: it now also runs a hook negative control, `hook_negative_control`:
  on every sampled case the hook must reject the reference moved by
  0.5 |ref| + 1 with fixed cells exact; a case whose every cell is fixed
  (p6's exact family) is skipped, `applicable` counts the rest. Since review
  Astra 2, #5: a rejection counts only when the hook returned false (a hook
  that raised is counted in `check_raised`, not as a rejection), and the hook
  must also accept the unmodified reference on every case
  (`accepted_valid`); `ok` requires every applicable case rejected, every
  case's reference accepted and no raise.)
- **p6's `sparse` regime has a fixed size** (it overrides every size), so
  unlike the other regimes it does not move with the call's drawn size.
- **A/A** (fixed 4 Dec: independent evaluations, every regime, balanced
  order). Remaining: 10 evaluations give rough p05/p95 only; the default
  costs about 10 x (15 repetitions x every regime) baseline pairs.

### Overnight review 1 (`../reviews/review_overnight_harness_1.md`)

Still open after the round-2 fixes:

- **Credential paths.** `judge_stderr.txt` is now redacted line by line
  before it is written (4 Dec, review Astra 2, original #6), but a line is
  the unit: a credential split across two lines by a provider's logger would
  not be recognised. litellm's own logger is never exercised by a test (the
  tests patch `litellm.completion`).
- **Request time limit.** The 15-minute shell timeout counts from the start
  of the agent's command, so work the command does before `./bench` (a
  local build) eats into it; the judge's 780 + 90 s budget assumes
  `./bench` is called early. Several live trials on one machine can make
  requests wait for the lock and end in judge errors ("machine busy").
- **Toolchain identity.** The compiler and SDK are identified by their
  `--version` text only; the binaries are not hashed.
- **Determinism.** A kernel could keep results in a file outside its
  scratch only if the sandbox allowed it (it does not); within one process
  any same-input repeat can be replayed, which is why B runs in a new
  process. A race that depends on the core count is not probed.
- **Stop latency** is recorded per repetition, not corrected for: the
  subtracted overhead is the single-threaded baseline's.
- **Workload sizes are fixed** (unscored; documented in MEASUREMENTS.md,
  section 3).
- **Command categories and code features are crude** (`make` in a heredoc
  counts as a build, `julia` as a build; `force_inline` counts every
  `inline`; `#` inside a Python string is taken as a comment). Analysis only.
- **`PricedModel.query` re-implements mini-SWE-agent 2.4's `query`**; a
  scaffold upgrade could diverge silently. No pin test yet.

### Overnight Astra review (`../reviews/review_overnight_harness_astra.md`)

Still open after the round-2 fixes (two of them fixed later):

- **Judge-side work after the deadline** (fixed 4 Dec, review Astra 2, #2):
  every judge-owned step now ends by the request's reply deadline. Limit: an
  in-process oracle call is interrupted by an interval timer in the judge's
  main thread only (elsewhere it is checked after the call), and C code that
  never returns to Python is not interrupted.
- **Regime 1 is always timed first** (fixed 4 Dec, review Astra 2, §2.3):
  the scored call now runs at a random place among the scored regimes.
- **Integer outputs.** `Buffers` allocates every output as float64 and the
  fixed-cell comparison converts to float64; an integer task needs the
  declared dtype kept first (Astra, end of section 2). Current tasks are
  float64 only.
- **Submission A/A** uses the first five calls of a balanced final-length
  run (Astra #11 remainder).

### Overnight review 2 (`../reviews/review_overnight_harness_2.md`)

Fixed: #1 (measurement-only failures), #2 (session vs batch evaluator), #3
(exact-family replay), #5 (compaction thinking, against a scripted provider
only), #6 (tests), #7 (docs), #8 (batch tie-break), #9 (`_flock_within`
race, wall-time exclusion); the hook return contract and the wall-time
share from the earlier draft. Still open:

- **#4 Phase recognition.** Manifest names are random, but the command
  sequence and counts reveal the phase (hidden `load, go`; timed `load,
  warmup, empty x20, go...`; exact repeat a second `go`; determinism three
  `load, go` at the end). Documented, not shuffled (the scored call's place
  among the regimes is shuffled since 4 Dec). The
  measurement-only determinism probe can therefore be special-cased; the
  scored exact-family rule no longer depends on it (fresh process).
- **Timing table of MEASUREMENTS.md section 3** predates the new-process
  determinism repeat, the baseline validation and the exact-family fresh
  process; it was not re-measured (the machine was loaded).
- **Compaction with a real thinking model** is unverified: run one per
  thinking model before the study.
- **Unchanged open items** #9, #10, #12, #13, #15-#17 and the prepare/apply
  split (above); machine files not regenerated.

### Second Astra review (`../reviews/review_overnight_harness_astra2.md`)

Fixed: #1 (one judged input tree; changed, unverified or unknown session
identities not eligible), #2 (one reply deadline over judge work), #3 (the
starter's output checked on an incomplete pair), #4 (core trial.json first), #5 (hook control needs an accepted reference and an explicit rejection),
§2.3 (scored call at a random place), §2.5 (the regime inventory in
MEASUREMENTS.md and the 70 s claim), original #6 (judge log redacted before
it is written). Still open: original #5 (a second live trial's shell is not
under the machine lock), original #11 (submit A/A uses a prefix of a
final-length run), and the task-level P7 notes of its section 3 (out of this
harness change). Limits of the fixes: task.yaml and the oracle module are
loaded once at start, so a later edit to them is flagged and does not change
a verdict, but a helper the oracle imports only later would be read from
disk then; the toolchain is identified by its `--version` text only.
