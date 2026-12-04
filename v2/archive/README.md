# Archive: earlier states

Nothing in this folder is the current description of the study. Two parts are still in use: the harness sections (3–8, 10) of the design draft, which `harness/` was built to, and `reviews/`, where new review reports also go. The current files are listed in `../README.md`, "Main parts". The archive keeps what was true earlier, so that each change in `../CHANGES.md` can be checked against its source. Do not build on the rest. Links inside these files may point to paths that no longer exist; `reviews/README.md` maps old paths to new ones.

| File or folder | What it is | Replaced by |
|---|---|---|
| [`experiment-design-draft-2dec.md`](experiment-design-draft-2dec.md) | Design draft 6.1 (2 Dec), written for the twin design. Its harness sections (3–8, 10) still describe `harness/`. | [`../DESIGN.md`](../DESIGN.md) |
| [`task-text-versions/`](task-text-versions/) | The exact prompt each agent saw, per task and screen, recovered from the session records. What changed between versions, and why, is in `../problems/README.md`. | the current `spec.md` of each task in `../harness/tasks/` |
| [`screen-printouts/`](screen-printouts/) | The plain-text screen summaries that the screening reviews checked (`review_screening4_*.md`). The same data is in `../results/sessions.jsonl`. | [`../results/TABLES.md`](../results/TABLES.md) |
| [`reviews/`](reviews/) | Every independent review report, including failed rounds, with scores. Its README maps old paths to new ones. | — |
| [`harness-fix-history.md`](harness-fix-history.md) | Each harness fix made after the reviews, in order. The current behaviour is in [`../harness/README.md`](../harness/README.md). | — |

**Kept elsewhere, for practical reasons:**
- The twin tasks of the dropped twin design stay in `../harness/tasks/`, because the tests use them (`../harness/tasks/README.md`). Their signal-test results are Table S.1 in `../results/TABLES.md`.
- The signal-test and screen 1–3 session data stay in `../results/sessions.jsonl`, because the tables are computed from it.
- v1 (the Gray-Scott pilot, outside `v2/`) is unchanged.
