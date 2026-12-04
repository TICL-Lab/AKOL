## Earlier findings

1. **Termcheck attribution — partly fixed.** P6 with `seed=4`, `cases=1`, and an accept-all hook now reports zero detections, one `fixed_cells` rejection per term, and an overall failure. Other guard paths still misreport outcomes.
2. **No-retime regression test — partly fixed.** The test now uses fixed inputs and expected output. I reproduced the byte-for-byte match locally, but the supplied change omits required fixture data.
3. **Interrupted-rerun provenance — fixed correctly.** The exporter requires exactly one matching trial ID and compares the whole row. Changing only the new timing prevents it from acquiring the old batch’s date and repetition count.
4. **Scored-size exemptions — fixed correctly.** Both tests pin the four P6 sparse dimensions. Adding `decay_r1.R: [2, 2]` to P5 now fails even if the sampled value agrees with the new range.
5. **Retimed captions and fallback — fixed for the individual tables.** I verified P5 at 15 repetitions, P7 at 20, and a P7 `fallback, rank 2` row displaying submission 2’s own in-session score. The page introduction still contradicts that row.
6. **P6 particle-count limit — accepted and excluded from the score**, as requested.
7. **P6 variation test — fixed correctly.** Each of `nx`, `ny`, `nz`, and `npart` must vary across the 20 seeds, and repeated values are allowed.
8. **P7 — still passes review.** The Python last-row regression passed, including `R=1` and partial strides. I did not rerun the compiled judge path.

## New findings, ranked

| Severity | Location | Concrete failure |
|---|---|---|
| **Blocker** | [test_results_retimed.py:105](v2/harness/tests/test_results_retimed.py#L105) · [.gitignore:8](v2/harness/.gitignore#L8) · [changes2.diff:1249](changes2.diff#L1249) | All three fixture `recall.json` files are Git-ignored and absent from the supplied diff. A clean checkout fails at `copytree` before comparing any bytes. The diff also cuts off `sessions.jsonl` midway through record 11 of 38 and appends the next file marker to that line. Include the three recall files and the complete JSONL fixture. |
| **Should-fix** | [termcheck.py:151](v2/harness/akolbench/post/termcheck.py#L151) | Subtracting **every** guard rejection from the denominator lets a broken scaled reference pass. With two cases, I got one explicit hook rejection and one NaN perturbation. The term and overall report both returned `ok=True`. A malformed or nonfinite perturbation should fail the check even when another case demonstrates sensitivity. |
| **Should-fix** | [termcheck.py:72](v2/harness/akolbench/post/termcheck.py#L72) | The change-magnitude calculation runs before the shape guard. With expected shape `(3,)` and perturbed shape `(2,)`, termcheck raises `ValueError`. Omitting the output raises `KeyError`. Neither produces the promised `guard:shape` report. |
| **Should-fix** | [termcheck.py:77](v2/harness/akolbench/post/termcheck.py#L77) · [oracle_api.py:179](v2/harness/akolbench/oracle_api.py#L179) | The classifier infers who rejected the output from the hook’s own details dictionary. On finite, correctly shaped arrays, I had a hook explicitly return `(False, {"error": "nonfinite"})`. Termcheck reported a pre-hook guard rejection. The verdict needs to identify the source independently of hook-supplied diagnostics. |
| **Should-fix** | [termcheck.py:182](v2/harness/akolbench/post/termcheck.py#L182) · [termcheck.py:192](v2/harness/akolbench/post/termcheck.py#L192) | The negative control still credits generic guard failures. For a finite reference value of `1.6e308`, its constructed wrong value overflows. An accept-all hook then receives only the valid control, yet the control reports `applicable=1, rejected=1, ok=True`. |
| **Nit** | [make_tables.py:134](v2/results/make_tables.py#L134) | With a rank-2 fallback, the introduction still says the retimed tables show “each session’s best correct submission.” The same page correctly labels the runner-up in its row. “The submission selected by the batch” would cover both outcomes. |
| **Nit** | [make_tables.py:136](v2/results/make_tables.py#L136) · [test_results_retimed.py:152](v2/harness/tests/test_results_retimed.py#L152) | When every retimed row is withheld for a provenance mismatch, the page says “None has been re-timed,” and the test requires that wording. A batch did run in this scenario. Reporting that no verified retimed measurements are available preserves that distinction. |

I verified both the live table and the complete local fixture against their expected bytes in memory. The read-only environment precluded running the file-writing results tests end to end.

SCORE: 6/10