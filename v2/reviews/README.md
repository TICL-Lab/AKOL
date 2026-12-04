# Independent reviews

Every v2 deliverable was reviewed in a fresh context that had not seen the work being built: by Claude Opus 5.5 through the API (the same model family as the builder), or by "Astra", an OpenAI GPT model run through the Codex CLI (a different vendor). The problem set, P6, and the screening conclusions were reviewed by Opus only. The bar to pass was 7/10. Failed rounds are kept, because each fix in `../CHANGES.md` and `../archive/harness-fix-history.md` answers a point in one of them. The harness had three rounds: round 1 (first audits), round 2 and round 3.

**Old paths.** The reviews were written before this folder was reorganized, so their paths are the old ones:

| Old path | New path |
|---|---|
| `v2-next/`, `v2-fix/`, `v2/` (harness copies) | `harness/` |
| `team/PROBLEM_SET.md`, `docs/PROBLEM_SET.md` | `problems/PROBLEM_SET.md` |
| `TABLES.md` | `results/TABLES.md` |
| `docs/EXPERIMENT_DESIGN.md`, `EXPERIMENT_DESIGN.md` | `archive/experiment-design-draft-2dec.md` |
| `harness/FIX_HISTORY.md`, `FIX_HISTORY.md` | `archive/harness-fix-history.md` |
| `round4_brief.md`, `round4_astra.md`, `round4_fable.md` | `archive/problem-proposals/` |
| `STATUS.md`, `team/OVERNIGHT.md` | the author's working notes, not published; their content is in `CHANGES.md` |

| File | What was reviewed | Reviewer | Score |
|---|---|---|---|
| `harness_review_claude.md` | harness, round 1 (3 Dec) | Claude | not scored |
| `harness_review_astra.md` | harness, round 1: found the write-through-link and early-timer defects | Astra | not scored |
| `review_overnight_harness_1.md` | harness, round 2 | Opus | 6 |
| `review_overnight_harness_astra.md` | harness round 2, and tasks P5, P6, P7 | Astra | harness 6; P5 7 (pass), P6 8 (pass), P7 6 |
| `review_overnight_harness_2.md` | harness, round 3 | Opus | 7 (pass) |
| `review_overnight_harness_astra2.md` | harness round 3, and P7 after the redesign | Astra | 7 (pass); its remaining points were fixed afterwards and not re-reviewed |
| `review_overnight_problemset_1.md`, `_2.md` | problem set | Opus | 6, then 7 (pass) |
| `review_overnight_tasks_1.md`, `_2.md` | tasks P5, P6, P7 | Opus | round 2: P5 6, P6 7 (pass), P7 5. P5 and P7 were then changed; P5 passed with Astra (above), P7 with both reviewers. |
| `review_overnight_p7_3.md` | P7 after the redesign (chained solves, mirrored coupling) | Opus | 7 (pass) |
| `review_overnight_screening_1.md`, `_2.md` | conclusions from screens 1–3 | Opus | 5, then 7 (pass) |
| `review_screening4_1.md`, `_2.md` | conclusions from screen 4 | Opus | 6, then 7 (pass) |
| `review_changes_4dec_astra1.md` to `_astra3.md`, `review_changes_4dec_opus.md` | changes after the screens: P7 last-row check, P6 `sparse` size drawn per call, `termcheck` using the task's `check` rule, re-timed results in the tables | Astra (rounds 1–3), then Opus (round 4; Astra's quota had run out) | 6, 6, 6, then 7 (pass) |
