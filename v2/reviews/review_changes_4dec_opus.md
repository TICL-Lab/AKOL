# Fourth review: AKOL v2, 4 Dec changes

**Verdict:** all three third-review findings are fixed. No blockers remain. Two should-fix items are left: re-timed table wording, and P6 gate and documentation follow-through.

## Third-review findings

| # | Finding | Verdict |
|---|---|---|
| 1 | A fixed cell moved in `a` hid NaN in `b` | **Fixed.** `oracle_api.guard_failure` runs each guard over every output before moving to the next guard (missing → shape → nonfinite → fixed_cells). The `a`-fixed / `b`-NaN case now returns `guard:nonfinite`, which is in `BROKEN`, so the term fails. Both paths are tested (`test_nan_in_one_output_…`, hook and no-hook). |
| 2 | `_judge` subtracted on the first guard's verdict | **Fixed.** Magnitude is computed only after presence and matching shape are confirmed for all outputs (termcheck.py `_judge`, the `all(...)` gate). The absent-`b` and short-`b` cases return `("guard:missing", 0.0)` and `("guard:shape", 0.0)`. Both are tested. |
| 3 | Glossary pointed at the best submission | **Fixed.** The glossary now says "the submission shown in the row" and distinguishes in-session from batch selection. It is updated in make_tables.py:152, TABLES.md and the fixture. |

## Remaining findings

### Should-fix

**make_tables.py, `RETIMED` intro branch: claims re-timed times exist when there are none.**
- **Code:** `RETIMED = [s for s in SESSIONS if s.get("retimed")]` is truthy for rows whose status is `infrastructure_error`.
- **Scenario:** this is exactly what OPEN_WORK item 1 will hit when run from the current harness ("evaluator is different").
- **Effect:** the intro then says "Tables marked re-timed instead give the times of one `akol final-batch` run … Studies re-timed: screen4", but every row in those tables is "–". This is the same class of defect as the earlier all-withheld wording, which was fixed only for provenance mismatches.
- **Test gap:** `test_a_study_with_no_valid_retime_still_gets_a_full_table` does not assert the intro.
- **Fix:** key the intro on at least one row with `status in ("ok", "failed")`.

**P6 S4 not re-run despite the card's own rule (p6-deposit/authoring/card.md, "Task versions").**
- The card says any change to task.yaml such as item 16 "makes a new version: re-run S1 tests and S4 after it".
- Only a correctness re-check of six screen-2 kernels was done. The sparse-regime S4 numbers (recipe 0.51×, expert 1.41×) are from the fixed size.
- **Fix:** either re-run S4, or mark S4 "pass at the old fixed size; not re-measured".

**Stale cross-references after item 8 closed.**
- P5 card S1 and P6 card S1 still say "`akol termcheck` uses rtol/atol, not `check` (`OPEN_WORK.md` item 8)".
- A reader checking the gate evidence gets the opposite of what CHANGES and the README now say.

### Nits

- **test_task_p6-deposit.py, comment above `test_sparse_regime_size_varies…`:** it says "no size repeats in 20 calls", but the test deliberately permits repeats. The comment contradicts what the test checks.
- **backends/__init__.py `draw_plan`:**
  - The ranged draws are consumed after `timed`.
  - The test verifies only the hidden and timed prefix.
  - If anything downstream draws further from the same `sizes` stream, P6's later draws shift silently.
  - Other tasks consume nothing extra, so they are unaffected.
  - A one-line assertion that the stream is not reused, or a comment, would pin this.
- **termcheck `step_check`:** a `fixed_cells` guard on a fewer-steps row sets `differs=False` and fails the step check. Terms instead treat the same guard as "not applicable". This is conservative and no current task triggers it, but the README states "the step checks use the same rule".
- **p5_kernel_reading.md:** contradicts itself on the debug hooks.
  - The Opus 1 row cites `sandbox.py clean_env`, stating that the judge runs with a clean environment.
  - The conclusions say "I did not check the judge's environment."
- **make_tables.py `retimed_tables`:** `names` is truncated to `nreg`. If a batch row ever carries more speedups than the screen's regime list, the cells are misaligned with the header. This cannot happen with current data.

## Areas checked and found correct

- **`judge` stage attribution:** taken from control flow. The `hook_raised` and `guard:*` stages are never read from details.
- **`verdict` booleans:** unchanged. Only the reported reason can differ when two outputs fail.
- **Hook control:** finite wrong output; `accepted` counts only the hook's own acceptance.
- **Term rule:** `broken == 0 ∧ applicable ≥ 1 ∧ detected == applicable` is sound. `check_raised` correctly lowers `detected`.
- **P7 last-row check:**
  - Runs after all step checks, so the inputs are already finite and correctly shaped.
  - `array_equal` treats ±0.0 as equal, as the comment says.
  - The `R=1` and `n=1` cases are covered.
  - The must-fail kernel is listed in the S1 set.
- **`_workload_ranges` validation:** checks the bounds, the max size and the workload name.
- **Export provenance:**
  - Requires exactly one matching row and whole-row equality.
  - The SystemExit in `retimed_row` is unreachable after the provenance check passes.
  - Untouched sessions from a partial rerun stay consistent with the old batch.
- **Fixture byte test:** independent of the live data.

I did not execute anything; this review is from the diff alone. The two accepted limits (P6 sparse identifiable by particle count, and the local_cpu.py:1258 follow-up) are excluded.

SCORE: 7/10