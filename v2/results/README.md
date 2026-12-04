# Results data

This folder holds the data behind every number in the study, and the scripts that turn it into tables. What the numbers mean is in [`../RESULTS.md`](../RESULTS.md).

| File | What it is |
|---|---|
| [`TABLES.md`](TABLES.md) | Every table: per session, per model, per regime, and recall. Generated; do not edit by hand. |
| `sessions.jsonl` | One line per agent session (151 lines). It records the study, task, model, steps, cost, how the session ended, and every judged submission with its speedups. |
| `recall/` | One folder per recall call (60), each with its `recall.json`. |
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

The command keeps the rows of other studies and replaces those of the study named. The full steps after a screen are in [`../CONTRIBUTING.md`](../CONTRIBUTING.md), "Running a screen".
