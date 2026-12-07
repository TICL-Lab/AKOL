# Results data

This folder holds the data behind every number in the study, and the scripts that turn it into tables. What the numbers mean is in [`../RESULTS.md`](../RESULTS.md).

The data cover three tasks: P5 (mixed-precision matrix-vector product), P6 (charge deposition) and P7 (sparse triangular solve), plus the earlier twin-design tasks. Every timing was taken during a session, on one laptop with three sessions running at once. Screen 4's final kernels were also re-timed one at a time on a quiet machine (6 Dec); those tables are marked **re-timed**. Read the numbers as screening data, not confirmed results.

| File | What it is |
|---|---|
| [`TABLES.md`](TABLES.md) | Every table: per session, per model, per regime, and recall; per screen also time and speed-of-light (SOL) fraction with bootstrap intervals, cost and tokens, fast_p, and the pre-specified permutation test of model differences. Generated; do not edit by hand. |
| `sessions.jsonl` | One line per agent session (151 lines). It records the study, task, model, steps, cost, tokens, active time, how the session ended, the first correct version, and every judged version with its speedups; for screens 1-4 also, per regime, the candidate's and the starter's median time and the SOL fraction (corrected, with the value the session saw kept as `*_recorded`); re-timed results from `akol final-batch` when they exist (screen 4). |
| `aa/` | The noise floor (A/A test) of P5, P6 and P7: each task's starter timed against itself, 30 evaluations of 15 repetitions (`akol aa`, 5–6 Dec). Summarised in `../RESULTS.md` §3. |
| `recall/` | One folder per recall call (60), each with its `recall.json`. |
| `p5_kernel_reading.md` | What the best kernel of each screen-4 session on P5 (mixed-precision matrix-vector product) actually does, read from its code. |
| `make_tables.py` | Builds `TABLES.md` from `sessions.jsonl` and `recall/`. |
| `export_sessions.py` | Builds `sessions.jsonl` from the raw session records, which are not in the repository. |

**Rebuild the tables:**

```sh
python3 make_tables.py
```

**Add a new study** (needs the raw records under `harness/trials/`):

```sh
python3 export_sessions.py <study>=<trials dir>
```

The command keeps the rows of other studies and replaces those of the study named. If `akol final-batch` has been run on the study, each session with a `final.json` gets a `retimed` field (the batch's status, the re-timed submission, its regime speedups in the batch and in the session), and `make_tables.py` adds tables marked **re-timed**. A `final.json` that does not equal its trial's row in the study's `final_batch.json` (for example after a batch rerun that stopped part way) is not used: the session gets `retimed_provenance_mismatch` instead, and the script prints a warning; `TABLES.md` then says that no verified re-timed measurements are available for it. Sessions without one are exported as before, and `TABLES.md` is unchanged when no row has re-timed data. The full steps after a screen are in [`../CONTRIBUTING.md`](../CONTRIBUTING.md), "Running a screen".

**Speed of light.** `export_sessions.py` recomputes the SOL time of every judged version from the sizes in its `result.json` and the peaks the session used (`environment.calibration`), with the formulas of EXPERIMENT_DESIGN.md section 4.3: every input read once and every output written once over the whole timed call, a division counted as 4 flops. On 5 Dec these replaced the P5 and P7 formulas, which counted the matrix once per product or solve; with the old formulas 28 sessions had a fraction above 1 in at least one regime of a correct version (27 of them carry the judge's flag `sol_fraction_above_one`); with the new ones none has. Since 6 Dec the SOL fields use the laptop's peaks as re-measured on 5 Dec (`python3 export_sessions.py --peaks ../harness/machines/<host>.json`; the 3 Dec values the sessions saw had a 16% higher flop rate). An export resets the studies it names to the sessions' own peaks, so run `--peaks` again after each export, then `make_tables.py`. The formulas per task version are in `SOL` at the top of the script; the harness test `test_results_sol.py` checks that they agree with the current `task.yaml` files. A session folder without judge records is exported without the per-regime fields.
