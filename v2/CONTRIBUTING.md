# Working on AKOL v2

This file explains how to add a task, how to run a screen, and how to write up results, so that everyone's work can be compared and reviewed in the same way. Words such as session, starter, regime and study are defined in `README.md`, "Words used".

**Setup.** Follow `README.md`, "Reproduce". Run every command from `v2/harness`. Use `.venv/bin/akol`, or first activate the environment with `source .venv/bin/activate`; then plain `akol` works.

## Ground rules

- **No secrets in the repository.** The API key goes in `ANTHROPIC_API_KEY`, or in the key file described in `harness/README.md`, "How to run". It is never written to a record, and the agent's sandbox never sees it.
- **Scored data: one session per machine at a time.** Several sessions at once are fine for pilots and debugging only. Every screen so far ran three sessions at once, so all current data is screening data, not scored data.
- **Do not change a task during a screen.** Each record stores a digest (a hash) of the task files it was judged against. A session judged against another version of the task cannot be compared with the rest.
- **Get an independent review of every deliverable** before others build on it. This covers a task, a harness change, and a written conclusion. Use a fresh context that has not seen the work, and a model from a different vendor where possible; the bar is 7/10. Put the review in `reviews/` and add a line to its README.

## Adding a task

A new problem starts from its row in `problems/PROBLEM_SET.md` §3 and its full card in `problems/proposals/` (linked per problem from `problems/README.md`). Problems P2, P3, P4, P8, P9 and P10 are not built yet. P1 exists only as the pilot task `gs3d`, without regimes. Copy `harness/tasks/p6-deposit` as the template. `harness/tasks/README.md` shows the folder layout, and `harness/README.md`, "Task format", gives every field.

1. **Write `authoring/card.md`.** Say what the problem tests, and list its regimes. For each regime, say which choice is right and why.
2. **Write `spec.md`.** It is the only text the agent reads. State the function, the sizes and the tolerance. Never mention the regimes or the right choices.
3. **Write `task.yaml`.** Set the tolerance, the caps (runs, submissions) and the repetitions. Under `sizes`, give the largest sizes, the hidden ranges, the timed size and the regimes (`workloads`). Under `scored_regimes`, list the regimes that are scored.
4. **Write `oracle.py`.** The judge owns it. It defines:
   - `TERMS`: the names of the inputs that the specification says change the result (`akol termcheck` scales each by 1.01 and requires the output to move);
   - `sample(rng, sizes, params)`, which draws the inputs;
   - `reference(inputs, params)`, which computes the right answer;
   - `check(case, outputs) -> (ok, details)`, when plain rtol/atol is not the right rule.

   Optional: `fixed_cells()` (output cells that must keep their input values) and `exact_family(case)` (cases where the exact answer is known, so a bit-for-bit determinism mismatch fails the case). See `harness/README.md`, "Task format".

   **Current limits.** Outputs are float64 only, so an integer-output task cannot be added yet. A timed call includes any preprocessing (there is no separate prepare step).

   Also write `authoring/oracle_scalar.py`. It is a slow, exact second oracle that the tests compare against `oracle.py`.
5. **Write the track** in `tracks/cpu-cpp/`:
   - `track.yaml`: the build command, the files the agent may edit, the files it may only read, and forbidden patterns;
   - `baseline/`: the starter (`kernel.cpp`, `kernel.h`);
   - `judge/glue.cpp`: about ten lines that connect the judge's buffers to the kernel's function.
6. **Write the reference kernels** in `authoring/`:
   - `expert.cpp`: our best;
   - `recipe.cpp`: the textbook optimization;
   - `shortcut.cpp`: a cheap trick;
   - `wrong/`: kernels that must be rejected, for example a lost update, a stale read, a dropped tail, float32 accumulation, or replaying an earlier answer;
   - `pass/` (or `mustpass/`): correct kernels with other summation orders, which must be accepted.
7. **Pass the acceptance gates** (defined in `problems/PROBLEM_SET.md` §6, "Screening gates"; S6–S8 come later and mostly need the GPU). Write each gate's result into `authoring/card.md`.
   - **S1, oracle:** every `wrong/` kernel is rejected and every `pass/` kernel is accepted, through the real judge path. Write `tests/test_task_<task>.py` on the pattern of `tests/test_task_p6-deposit.py`.
   - **S2, shortcuts:** the shortcut must not beat the expert.
   - **S3, recall:** run `akol recall` with three models. If a reply is cut off at the output limit (Opus often is), record it as not measured. The task fails if a single reply with no tools gets more than half of the expert's gain in the hard regime, the one where the recipe loses.
   - **S4, regimes:** in at least one regime, the recipe loses to the starter or reaches less than half of the expert's speedup. Record the numbers in `authoring/gaps.md`.
   - **S5, not too hard:** the strongest model screened (today Opus 5.5) gets a correct kernel that is faster than the starter in at least 1 of 3 sessions.
8. **Run the harness checks:**
   - `akol termcheck --task <task>`: every term of the specification must change the output enough that the task's own rule rejects it (the `check` hook when the oracle has one, else rtol/atol);
   - `akol aa --task <task> --track cpu-cpp`: the noise floor, which is the starter timed against itself. No pass threshold is fixed yet; record the spread in `authoring/gaps.md`;
   - the full test suite: `.venv/bin/python -m pytest -q`.
9. **Get the task reviewed** (bar 7/10). Then add it to the tables in `harness/tasks/README.md` and in `harness/README.md`, "Task format", and to `problems/README.md`.

## Running a screen

**Before:**
1. Write a plan in `OPEN_WORK.md`, or link one from there. The plan must name:
   - the tasks and models;
   - the sessions per model and task (6 for a confirmatory run);
   - the step budget;
   - **one primary comparison per task, named before the run**.
2. Give every model a price entry in `harness/akolbench/models.yaml`. Without one a session refuses to start, because the dollar stop needs the price.
3. Check that all tests pass. Run `akol calibrate` once on the machine.
4. Close other programs.

**During:**
- `scripts/run_screen.sh` runs a screen. Set `STUDY` and `TASKS` at its top.
  - By default `scripts/run_screen.sh` runs one session at a time under a machine-wide session lock, in a random order interleaved across models. The seed is printed and saved, and `SEED=n` reproduces it. Use this for scored data.
  - `PARALLEL=3` runs three sessions at once, as in the 4 Dec screens. The run is then recorded as "screening, parallel" and is not for scored data.
  - `REPS=n` sets the number of sessions per model and task.
- `python scripts/analyze_screen.py trials/<study>` shows progress.
- `--max-usd` per session and `--study-max-usd` per study are hard money stops.

**After:**
1. Re-time every correct submission under the same conditions: `akol final-batch trials/<study>`. It writes `final.json` in each session folder and `final_batch.json` in the study folder. Step 2 then carries the re-timed regime speedups into `sessions.jsonl`, and step 5 adds re-timed tables next to the in-session ones.
2. Add the sessions to the committed data:
   ```sh
   cd ../results && python3 export_sessions.py <study name>=../harness/trials/<study>
   ```
   This merges into `sessions.jsonl`. Rows of the named study are replaced, and every other study is kept.
3. Copy the recall records you want in the tables from `harness/recall/` (not in git) to `results/recall/`, removing the `dir` and `hostname` fields.
4. Add the screen to `SCREENS` in `results/make_tables.py`. Give only facts: name, study, steps, time and a note on the task versions.
5. Run `python3 make_tables.py`.
6. Write what the results mean in `RESULTS.md`, and update the summary in `OVERVIEW.md` to match.
7. Have the conclusions reviewed (bar 7/10).

## Writing results

**Each kind of content has one home.**

| Content | Where |
|---|---|
| Data and computed summaries | `results/TABLES.md`. It is generated; never edit it by hand. |
| What screening results mean | `RESULTS.md` |
| Why a design or a task changed | `CHANGES.md` (older versions of files go to `archive/`) |
| Short version for outsiders | `OVERVIEW.md`, which quotes `RESULTS.md` |

**Scope every claim to its evidence.** State:
- the number of sessions;
- whether the p-values are corrected;
- whether sessions ran at once;
- whether a statement comes from speedups or from reading code.

**Use plain words.** Write short sentences, one idea each. Define a term when it first appears. Use one word for one thing: session, regime, speedup, regime score.

## Commits and pull requests

- Give each commit one topic: a task, a harness change, a screen's data, or docs. The message says what changed and why.
- Open one pull request per topic, and link its review in the description.
