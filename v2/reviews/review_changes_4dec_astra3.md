**SCORE: 6/10.** The fixture blocker is fixed. I would hold the merge because a malformed multi-output reference can still pass `term_check` or crash it, depending on which output fails first.

### Earlier findings

| # | Verdict |
|---|---|
| 1. Termcheck attribution | **Partly fixed.** The P6 `seed=4` case correctly reports zero detections and fails. A fixed-cell rejection can still hide a malformed later output. |
| 2. No-retime regression | **Fixed.** The diff contains all 38 session records and three recall files. Rendering the fixture reproduced the expected bytes. |
| 3. Interrupted-rerun provenance | **Fixed.** The exporter requires exactly one matching trial ID and compares the whole row. Changing only its timing caused the row to be withheld. |
| 4. Scored-size exemptions | **Fixed.** Both tests pin the exemptions to the four P6 sparse dimensions. Both passed. |
| 5. Retimed captions and fallback | **Fixed for the captions and introduction.** I verified P5 at 15 repetitions and P7 at 20. The rank-2 row displayed submission 2’s own in-session score. |
| 6. P6 particle count | **Accepted limit.** Excluded from the score as requested. |
| 7. P6 variation test | **Fixed.** The 20-seed test passed. It checks each dimension independently and permits repeats. |
| 8. P7 last-row check | **Still passes.** The Python regression passed for `R=1` and partial strides. I did not rerun the compiled judge path. |

### Findings raised in the second review

| Finding | Verdict |
|---|---|
| Missing or truncated fixture | **Fixed.** `changes3.diff` passes the reverse-apply check. `git check-ignore --no-index` confirms that fixture recall files are admitted and ordinary run outputs remain ignored. |
| Broken perturbations removed from the denominator | **Partly fixed.** A reported `missing`, `shape`, or `nonfinite` now fails the term. An earlier `fixed_cells` failure can prevent that report. |
| Guards before magnitude | **Partly fixed.** The single-output regressions pass. A malformed second output can still raise during subtraction. |
| Hook attribution from its details | **Fixed.** A hook returning `(False, {"error": "nonfinite"})` on valid arrays counted as a hook rejection. `judge` supplies the stage independently. |
| Negative-control overflow | **Fixed.** At `±1.6e308` the constructed output stayed finite and reached the hook. The accept-all hook received zero rejection credit. |
| Introduction contradicts fallback | **Fixed.** The introduction now identifies the submission selected by the batch. |
| All-withheld wording | **Fixed.** With every row withheld, the page reports “No verified re-timed measurements are available.” The no-batch fixture still matches byte for byte. |

### New findings, ranked

| Severity | Location | Concrete failure |
|---|---|---|
| **Should-fix** | [oracle_api.py:176](v2/harness/akolbench/oracle_api.py:176) · [termcheck.py:168](v2/harness/akolbench/post/termcheck.py:168) | With two outputs and two cases, the hook detected case 1. In case 2, output `a` changed a fixed cell and output `b` contained NaN. The guard returned `fixed_cells` before inspecting `b`. Both the term and overall report returned `ok=True` with `applicable=1`. The no-hook path also passed, counting both cases as detected. Check every output for structural and finiteness errors before exempting a case for fixed cells. |
| **Should-fix** | [termcheck.py:86](v2/harness/akolbench/post/termcheck.py:86) | `_judge` uses the first guard result to decide whether it can subtract **all** outputs. I reproduced `KeyError` with a fixed-cell mismatch in `a` and an absent `b`, and `ValueError` with NaN in `a` and shape `(2,)` versus `(3,)` in `b`. Establish presence and matching shapes for every output before computing magnitude. |
| **Nit** | [make_tables.py:152](v2/results/make_tables.py:152) | The glossary still defines regime score for “all screen tables” using the session’s best correct submission. On the verified P7 fallback row, that definition points to submission 1 while the row reports submission 2. Define the metric for the submission shown, and qualify how the in-session tables select it. |

Eight focused pytest cases passed. I verified the fixture and live table bytes in memory because the checkout is read-only. The recorded `local_cpu.py:1258` follow-up is excluded from the score.