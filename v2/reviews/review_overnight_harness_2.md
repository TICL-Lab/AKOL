# Review of AKOL v2 → v2‑next (local CPU path)

**Scope.** I worked only from the diffs, the two tests files shown, README and MEASUREMENTS. I ran nothing. Where a claim depends on code that is not in the diff (`measurements.py`, `code_features.py`, `Judge.best`), I say so.

## (1) Status of the earlier findings

| # | Verdict | Evidence in the diff | Residual |
|---|---|---|---|
| **#1** Judge writes in candidate scratch | **FIXED** | • `Child.__init__`: `stderr=subprocess.DEVNULL`; `log=` and `self.log.open("wb")` are removed.<br>• `write_new_file` opens with `O_CREAT\|O_EXCL\|O_NOFOLLOW`.<br>• Manifests go into a judge‑owned `io`/`baseline_io`/`repeat_io`, passed as `candidate_profile(..., read_only=[io])`.<br>• `_folder()` uses `secrets.token_hex(8)` names.<br>• `test_d10_r1_…io_directory` now attacks `io/` directly: mkdir, symlink, unlink/rename/append of manifests. | `io/` is readable, so the child can list it. That is harmless for writes, but see defect 4. |
| **#2** Work after `done`; last slice unreachable | **FIXED on CPU** | • `timed_call` order: `start = perf_counter()` → `resume()` → `go/done` → `self.stop()` (killpg + `os.kill` SIGSTOP + `waitpid(WUNTRACED)`) → `read_slices` → end of interval → `copy_outputs` while still stopped.<br>• `pick_slices` uses `rng.integers(0, last + 1)`.<br>• `test_d10_r2` now spies on `os.kill`, `waitpid` and `perf_counter_ns` with distinct labels. | • `stable` is vacuous on CPU.<br>• Candidate stop latency lies inside the interval and is not subtracted (recorded as `*_stop_seconds`).<br>• The GPU `fetch` path reopens the gap by design. |
| **#3** Snapshot TOCTOU | **FIXED** | • `_read_editable` walks components with `O_NOFOLLOW` relative to `dir_fd`, plus `O_NONBLOCK`.<br>• It checks `fstat` (`S_ISREG`, `st_nlink == 1`, size) and reads at most limit+1 bytes from the same fd.<br>• `submit` now does `sandbox.freeze` before `snapshot`.<br>• `test_d10_r3` ticks over `open`, `fstat` and `read` and requires k ≥ 5 racing points. | None material. |
| **#4** Infrastructure failure selects the runner‑up | **FIXED** | • `select` returns `blocked_by` on `result is None or result.get("judge_error")`.<br>• `trial_row` classifies `termination == "error"` first.<br>• `JUDGE_RETRIES = 2` on the same plan.<br>• `execution_index` is recorded. | • A session/batch evaluator mismatch is not detected (defect 2).<br>• Ties among scores floored at 1 are broken by submission number (defect 8). |
| **#5** Cross‑trial load; shared repetition order | **PARTLY** | • `check` now holds `machine_lock`.<br>• `balanced_order` per job and per regime, with `order_seed` recorded. | • Other trials' agent shell commands are still unlocked; the README answers this with an operational rule only.<br>• Unlimited `./bench check` from trial B now queues on A's lock. With the new 720 s queue cap, that becomes "machine busy" judge errors in A. |
| **#6** Redaction after disclosure | **PARTLY** | • `secret_body` strips only `^sk-ant-[a-z]+\d*-` and windows the base64url body including `-` and `_`. `test_d1` uses a real‑shaped key.<br>• `_safe_failure` retry logging; `add_messages` no longer feeds mini's logger.<br>• Response and config allowlists; `suppress_debug_info`.<br>• `_redact_file(judge_stderr.txt)` after the judge exits; `trial.json` passes through `redact`. | • `judge_stderr.txt` is raw for the whole session, and stays raw if the runner is killed.<br>• `judge/events.jsonl` and `state.json` (which hold `repr(error)`) are never redacted.<br>• litellm's own logger is never exercised (the tests patch `litellm.completion`).<br>• Only `ANTHROPIC_API_KEY` is known to `redact`. |
| **#11** Overhead and A/A measure different things | **FIXED** (small residuals) | • `Child.overhead` follows `go`'s path: clock before resume, round trip, confirmed stop, slice readback; raw `samples` are kept.<br>• `aa_test` runs N independent evaluations (new seed, processes, size, balanced order); one ratio of medians per evaluation; per regime and regime geomean.<br>• `test_e11` checks the per‑evaluation values. | • The "submit" estimator takes the first 5 of a balanced 15. That is not the i.i.d. order a live submit uses, and the first 5 of a balanced 15 are themselves not balanced.<br>• With 10 evaluations, p05/p95 are rough (documented). |
| **#14** Budget after compaction; context estimate; rollback | **FIXED** | • `query()` runs `_check_budgets()` again after `compact()`.<br>• `pending_context_tokens()` = last prompt tokens + new chars / 3.<br>• On API failure: `n_calls -= 1`, `step_log.pop()`, `on_step(self.n_calls)`.<br>• Covered by `test_r14_*`. | See defect 5 on thinking stripping, which is new code in the same path. |

## (2) Defects in the new code, most severe first

### 1. Post‑evaluation code can turn a finished, scored evaluation into a judge error

MEASUREMENTS states that measurement‑only work is "never a judge error". The code does not enforce that.

- **In `Judge.submit`:** after `backend.evaluate` returns, `code_features(sources, self._starter())`, `sources_digest`, `environment(...)` and `result_digest` all run unguarded. They run on agent‑controlled bytes of up to 1 MB, before the entry is recorded.
- **In `_evaluate_inner`'s measurement block:**
  - `_determinism` catches only `CandidateError`. `spawn_repeat` (Popen, `mkdir`), `_folder`, `make_case` and `bitwise_diff` can raise anything else.
  - `_workloads` catches only `InfrastructureError`.

**Failure scenario.** Suppose `code_features` raises or backtracks catastrophically on some source; a non‑UTF‑8 byte in a C++ comment is a plausible trigger, but check how `code_features.py` decodes. Then:
- Every `submit` of that file ends in `JUDGE ERROR`. The agent cannot get it scored and gets no feedback.
- The completed evaluation is discarded.
- This work also runs outside the request deadline, so a hang outlives the 15‑minute bench timeout.

A transient `EAGAIN` while spawning the determinism child has the same effect on a correct submission.

**Fix.**
- Wrap every measurement‑only step in `try/except Exception` and record `{"error": type(e).__name__}` in the result.
- Cap `code_features` input (decode with `errors="replace"`, add a time limit) or run it after replying.
- Add a test that monkeypatches `code_features` to raise and asserts that the submit is still scored.

### 2. The final batch never checks that it uses the session's evaluator

`evaluator_snapshot` is taken when the backend is built. In `final_batch` that is at batch start, and `run_job` only rejects `evaluator_changed_since_start`, i.e. a change *during* the batch.

**Failure scenario.**
- Trials run over several days while the oracle, or `final_batch.py` itself, is edited.
- In‑session correctness and ranking come from evaluator X; re‑timing and the score come from Y.
- Nothing is recorded, and "one batch never mixes evaluators" gives false comfort.
- In addition, `trial.json`'s `evaluator` is hashed from disk at trial *end* (`_measurement_summary`), not taken from the judge's snapshot.

**Fix.**
- In `trial_row`, compare each selected submission's stored `result["evaluator"]` (minus `authoring_sha256`) with the batch snapshot. Flag a mismatch, or treat it as `infrastructure_error`.
- Write the judge's snapshot into `trial.json`.

### 3. The scored exact‑family determinism gate can be defeated by replay

In `_hidden`, the repeat is `child.timed_call(case, rngs["extra_slices"], …)`: the same `case` in the same process, with no new `load`.

The sequence `load, go, go` with no `warmup` occurs nowhere else, so the repeat is identifiable. A racy kernel can:
1. memcmp the inputs (or simply note that no `load` came between the two `go`s), and
2. copy back its previous output.

The repeat is then bit‑identical every time. This is the very replay that motivated moving the measurement‑only check to a fresh case in a new process (review 2, #8), but the *scored* rule (PROBLEM_SET 4.5) kept the weak form. `test_x1` uses a kernel that does not cache, so it cannot see this.

**Fix.** Run the exact‑family repeat on a fresh exact‑family case in the `repeat` child that already exists. Alternatively, on exact‑family cases simply require bit equality with the (exact) reference, which is what p6's hook claims to do already. Add a caching‑racy kernel test.

### 4. "Opaque" manifest names hide less than the README and test `a3` claim

The child still sees the command sequence:
- hidden cases: `load, go`;
- timed and regime calls: `load, warmup, empty×20, go…`;
- exact‑family repeat: `go, go`;
- determinism: three loads without warmup, after everything else.

It can also list the `io/` directory. Regime 1 is always first. So the phase (hidden, scored, regime position k of a fixed count, determinism) is recoverable by counting.

`test_a3`'s claim that "nothing private reaches the child" overstates this. The cost is low: regime identity is inherent in the inputs anyway. But it does enable defect 3, and lets a candidate behave deterministically only during the determinism probe.

**Fix.** State the limit in the docs. If it matters, interleave and shuffle hidden, determinism and repeat calls, and add warmup/`empty` everywhere.

### 5. Thinking stripping on compaction is unverified against the provider

`strip_thinking(recent)` removes thinking blocks from the kept assistant turns. When extended thinking is active, Anthropic rejects a tool‑use continuation whose final assistant message does not begin with a thinking block ("a final `assistant` message must start with a thinking block").

The fix may therefore trade one HTTP 400 for another and end Fable trials as `error`. The README admits compaction was tested only with a scripted model.

**Fix.**
- Keep the most recent assistant turn's thinking intact, or drop thinking only where signatures cannot validate.
- Run one real compaction per thinking model before the study.

### 6. Tests that do not test what they claim

- **`test_d4_a_deadline_shortened_by_the_lock_wait_is_a_judge_error`:** it leaves 3 s of budget. That deadline also bounds the candidate *build* (`_build(..., deadline=self._deadline)`), and a clang build can exceed 3 s. The test can then pass through `deadline_stage = "build"` without ever reaching the slow regime it describes. Fix: patch `_build`, or assert `result`/`error` stage == `regime 2`.
- **`test_a2_many_slow_successful_replies…`:** it sets `child.deadline`, but production candidate children use `deadline_source` (a lambda over `backend._deadline`), and `child.deadline` is never set in production. A wiring bug in `deadline_source` would pass this test.
- **`test_d4_judge_answers_before…`:** checks constant ordering and `co_names`, not that `submit` actually puts the limits on the plan. It also ignores the fact that the 900 s shell timeout starts with the agent's command, not with `./bench`.
- **`test_d3_…baseline_output…`:** the comment "(planned order)" is stale. Verdicts now always run baseline first, whatever the order. The test passes for a different reason than it states.
- **`test_d7`:** uses `monkeypatch.setattr(measurements, "V2_ROOT_DIR", root, raising=False)`. If that attribute does not exist, the prompts and rubric edits are only detected because hashing happens to derive from `HARNESS_ROOT.parent`. Make it `raising=True`.
- **Missing tests:** no test covers measurement exceptions (defect 1), the session/batch evaluator mismatch (defect 2), or a caching nondeterministic kernel on the exact family (defect 3).

### 7. The documentation contradicts the score rule and the baseline rule

- **Score rule.**
  - MEASUREMENTS §5 (incumbent row) says "geometric mean of capped regime speedups".
  - Agent‑visible item 6 still says "geometric mean of the per‑regime capped scores".
  - The code (`regime_score`), README and the prompt use *raw* speedups.
- **Baseline on hidden cases.**
  - MEASUREMENTS §1 says the baseline's hidden‑case run "is never a judge error".
  - `_validate_baseline` (Astra #1) makes it one for every case the candidate got wrong.
- **Stale docstring.** The `local_cpu` docstring still describes determinism as "the candidate run twice more on one hidden case".
- **Fix.** Align these texts; analysts will read them.

### 8. Final‑batch tie‑breaking differs from the in‑session incumbent

- `select` sorts by `-score` only. Among correct candidates floored at 1.0 (regime geomean < 1), the lowest submission number wins.
- `progress_summary` breaks such ties by the uncapped value.
- The batch may then re‑time a worse raw candidate, and `trial_program` may still flip to `candidate` if it happens to measure > 1.

**Fix.** Use the key `(-score, -raw_geomean_or_speedup)`.

### 9. Smaller items

- **`_flock_within` race.** If SIGALRM fires after `flock` returns but inside `finally`, `_LockTimeout` escapes as a `judge_bug`. Ignore `_LockTimeout` once `flock` has succeeded.
- **Wall‑time exclusion of candidate code.** `measurement_seconds` still includes candidate execution (determinism A/A2/B, workloads: up to 4 × 120 s), all excluded from the agent's wall‑time stop. The stop is a safety stop, so this is acceptable but should be documented.
- **Timing table is stale.** The MEASUREMENTS submit‑time table predates the new‑process determinism repeat and baseline validation.
- **Unchanged open items.** #9, #10, #12, #13, #15–#17 and the prepare/apply split remain. Machine files are not regenerated, so SOL fractions are stale until `akol calibrate` runs.

## (3) Score

**Where it stands.**
- The critical items of the original review (#1–#4) are genuinely fixed, with real regression tests.
- Timing now brackets the work correctly on CPU.
- Selection fails safe.
- The A/A floor now has the right shape.
- Regime scoring is consistent across feedback, status, progress and the batch.

**What remains** is moderate:
- unguarded post‑evaluation code (defect 1);
- an unchecked session‑to‑batch evaluator link (defect 2);
- a scored determinism gate that a replaying kernel defeats (defect 3);
- an unverified provider interaction in compaction (defect 5);
- a few tests that pass for the wrong reason;
- documentation that contradicts the code.

Each fix is small. For a CPU screening study that runs one live trial per machine, with a pre‑study real‑model compaction check and the calibration regenerated, a careful senior reviewer would accept this with those minor fixes.

SCORE: 7/10