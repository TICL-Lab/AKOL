# Results data

This folder holds the data behind every number in the study, and the scripts that turn it into tables. What the numbers mean is in [`../RESULTS.md`](../RESULTS.md).

The data cover three tasks: P5 (mixed-precision matrix-vector product), P6 (charge deposition) and P7 (sparse triangular solve), plus the earlier twin-design tasks. Every timing was taken during a session, on one laptop with three sessions running at once; none has been re-timed on a quiet machine yet. Read the numbers as screening data, not confirmed results.

| File | What it is |
|---|---|
| [`TABLES.md`](TABLES.md) | Every table: per session, per model, per regime, and recall. Generated; do not edit by hand. |
| `sessions.jsonl` | One line per agent session (151 lines). It records the study, task, model, steps, cost, how the session ended, and every judged submission with its speedups; re-timed results from `akol final-batch` when they exist (none yet). |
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
