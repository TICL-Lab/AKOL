# Review of AKOL v2 → v2‑next

## Summary

The v2‑next diff fixes the two critical findings and most of the high ones. The CPU timing interval now contains the work. The judge no longer opens names in candidate‑writable directories. Snapshots read through validated descriptors. Final‑batch selection no longer turns missing measurements into outcomes.

The new code still has these defects:

- The credential redactor's fragment rule misses fragments of real keys whose secret part contains `-`. The tests use hex canaries, so they cannot see this.
- Several summaries of regime tasks use the regime‑1 speedup where the score uses the regime score.
- An exception inside an oracle's `check` hook becomes a judge error. Judge errors cost no cap, so a candidate that triggers one gets unlimited evaluations.
- Evaluation time can now exceed the 15‑minute bench timeout, so a submission can count without the agent seeing feedback.

Findings #7–#10, #12, #13, #15 and #16 of the earlier review remain open (MEASUREMENTS.md lists them). I scored the harness with those in view.

## (1) Status of the earlier findings

**#1, judge write outside scratch: FIXED.**
- `Child` now sends stderr to `DEVNULL`; the `log=` parameter and `self.log.open("wb")` are gone (protocol.py).
- Manifests go into a per‑child judge‑owned `io` / `baseline_io` directory (`local_cpu._child`). The child gets that directory through `read_only=[io]` in `candidate_profile`.
- Manifests are written with `write_new_file` (`O_CREAT|O_EXCL|O_NOFOLLOW`).
- The hidden, timed, regime, workload, baseline‑hidden and determinism folders all moved from `scratch/` to `io/`.
- Residual gap: `test_r1` plants links only at the old names in scratch. No test tries to create or replace an entry inside `io/` from the candidate. That write must be denied, otherwise `folder.mkdir()` raises and the candidate gets a free judge error.

**#2, interval does not contain the work; slice hole: FIXED on CPU.**
- `timed_call` now does `go → done → self.stop()` (SIGSTOP plus `waitpid(WUNTRACED)`), then `read_slices`, then ends the timer.
- `copy_outputs` happens while the child is still stopped, and no `fetch` is sent on CPU.
- `pick_slices` now uses `rng.integers(0, last + 1)`.
- `test_r2_output_finished_after_done_is_not_accepted` is a real regression test: the full copy contains NaN.
- Residual: `stable` is now always true on CPU (README says so). The GPU `fetch=True` path reopens the original hole by design and is unimplemented.

**#3, snapshot TOCTOU: FIXED.**
- `_read_editable` opens each path component relative to its parent with `O_NOFOLLOW`, plus `O_NONBLOCK`.
- It then runs `fstat` on the opened descriptor (`S_ISREG`, `st_nlink == 1`, size) and reads at most limit+1 bytes from it.
- `sandbox.freeze` now precedes `snapshot` in `run`/`submit`.
- Weakness: in `test_r3`, only the single `os.fstat` call ticks, so iterations k = 2…8 are vacuous. The test still fails on the old code.

**#4, infrastructure failure selects the runner‑up: FIXED.**
- `select` returns `blocked_by` when the top eligible candidate has a `None` result or a `judge_error`.
- `trial_row` classifies `termination == "error"` before anything else.
- Jobs that end in a judge error are retried up to `JUDGE_RETRIES` times on the same plan.
- The tests cover the two‑candidate case.
- Minor: retried jobs run after the whole first pass but keep their original `batch_position`.

**#5, cross‑trial CPU load and shared repetition order: PARTLY.**
- `check` now takes `machine_lock()`.
- Each batch job gets its own `balanced_order` (seed recorded), including each regime.
- Other trials' agent shell commands (local builds and benchmarks) are still not excluded. The README answers this with an operational rule ("one live CPU trial per machine"), not a mechanism.
- New side effect: unlimited `./bench check` calls from trial B now queue on the global lock and can delay trial A's evaluations.

**#6, credential redaction after disclosure: PARTLY.**
Fixed parts:
- An own tenacity loop logs only type and status (`_safe_failure`).
- `add_messages` no longer feeds mini's debug logger.
- Response and model‑config metadata are allowlisted; `litellm.suppress_debug_info` is set.
- `judge_stderr.txt` is redacted after the judge exits.
- The tests use synthetic canaries and scan stdout, stderr and logs.

Still open:
- The fragment rule is broken for real keys (new defect 1).
- `judge_stderr.txt` sits on disk unredacted for the whole session.
- litellm's own logger is never exercised: the tests monkeypatch `litellm.completion`.

**#11, overhead and A/A measure different quantities: PARTLY.**
- `Child.overhead` now follows the timed path of `go`: stop, resume, `empty`, confirmed stop, slice readback. Raw samples are kept.
- `aa.block_ratios` uses the score's ratio‑of‑medians estimator.
- Remaining problem: the blocks are consecutive repetitions inside one evaluation. Between‑evaluation variance (new processes, new warm‑up, a new timed size from `timed_range`) is excluded, so the noise floor is understated.
- With the default 30 A/A repetitions, the 15‑repetition "final" estimator yields 2 blocks, so its p05/p95 are meaningless.
- The A/A uses random order, not the batch's balanced order.
- For regime tasks, block statistics cover regime 1 only.

**#14, budget after compaction, context estimate, step rollback: FIXED.**
- `_check_budgets()` is re‑run after `compact()`.
- `pending_context_tokens()` adds the new text at 3 characters per token.
- On a failed call, `n_calls` is decremented, the step row popped and `on_step` re‑published.
- The tests (`test_r14_*`) exercise all three.

## (2) Defects in the new code, most severe first

### 1. Key fragments survive redaction for real keys (integrity)

`keys.redact` takes the secret body as `key.split("-")[-1]`. Anthropic key bodies are base64url and routinely contain `-` and `_`. So only the segment after the last hyphen is windowed, and it is often shorter than 12 characters, in which case nothing is windowed.

**Failure scenario:** a provider or proxy diagnostic quotes a bare 20‑character run from the middle of the key, with no `sk-ant-` prefix. It is written to trajectory.json, trial.json or judge_stderr.txt unredacted. `CREDENTIAL_PATTERN` only catches prefixed tokens. The tests use `os.urandom(40).hex()`, which has no hyphens, so this is invisible to them.

**Fix:** derive the body with `re.sub(r"^sk-ant-[a-z]+\d*-", "", key)` and window the whole remainder. Add a canary body containing `-` and `_`, and a test with an unprefixed mid‑key fragment.

### 2. Regime tasks: several "best" and "time" quantities use regime 1, not the score (scoring correctness)

- **`in_session_score` (needs checking):** `_session_summary` now reports `best["score"]`, but the code that chooses `best` is not in the diff. The old line was `trial_score(best["speedup"], True)`, which implies `best` is chosen by `speedup`. If that is still so, a regime task's `in_session_best_submission` / `in_session_score` is the submission with the highest regime‑1 speedup, not the highest regime score. `test_trial_scores_and_prompts_with_regimes` has a single submission, so it cannot detect this.
- **`progress_summary`:** `incumbent_speedup` and `no_improvement_streak` rank by `entry["speedup"]` (regime 1).
- **`final.json`:** `trial_seconds`, `batch_seconds` and `batch_speedup` stay regime‑1 values while `score` is the regime geometric mean. Any §10 time‑based analysis therefore disagrees with the score on exactly the three regime tasks.

**Fix:**
- Select `best` by `entry["score"]`.
- Base the incumbent on `score`, keeping the regime‑1 field separately.
- For regime tasks, either define `trial_seconds` per regime or set it to null with a note.

### 3. An exception in the oracle hook becomes a free evaluation (integrity)

`verdict()` calls `hook(case, outputs)` unguarded. `_hidden` and `_time_size` catch only `CandidateError`. Any other exception escapes `evaluate`, and judge errors do not use the cap.

**Failure scenario:** for p5, the hook rebuilds the chain from the candidate's own `y` and `s`. Finite but adversarial outputs (huge magnitudes, a malformed `s`) can make the oracle raise. The agent can then repeat this at no cost, and the judge‑error count of the trial rises.

**Fix:** wrap the hook call:

```python
try:
    found = hook(case, outputs)
except Exception as e:
    return False, {"error": "check_raised", "type": type(e).__name__}
```

Raise `InfrastructureError` only when the baseline's output makes the hook raise.

### 4. Evaluation time can exceed the bench command timeout (validity, agent experience)

Each submit now runs: the scored call, k−1 regimes at full repetitions, two or more workloads, baseline hidden cases, and two determinism repeats. Each call has a 120 s timeout (`caps.call_seconds`).

**Failure scenario:** a slow but correct candidate (or one that sleeps only on the large or regime sizes) on p7 makes 4 regimes × 5 repetitions × up to 120 s, about 40 min. That exceeds the 15‑minute shell timeout of the frozen `bench` client. The judge still records the submission and consumes the cap, but the agent never sees the feedback.

**Fix:** give the judge a per‑request deadline below the command timeout. On expiry, mark the remaining regimes `not_run`, skip the measurement‑only work, and record why. Alternatively raise the bench timeout above the worst‑case evaluation time.

### 5. `measurement_seconds` is double‑counted and too broad (wall‑time accounting)

`_evaluate_inner` adds the whole post‑scoring block (`measured … self._measure_seconds +=`). But `_time_size`, called inside `_workloads`, already adds its own `case_errors` time to the same counter. That time is counted twice.

The counter also includes `environment()`: subprocesses for `sysctl` and `pmset`, a compiler `--version`, and importing numba in the track Python (60 s timeout on a cold cache). All of it is excluded from the agent's wall time, so the safety stop is loosened by an amount the candidate can influence.

**Fix:** accumulate with a re‑entrancy guard, or only at the outermost level.

### 6. The fixed‑cell verdict is numeric, not bitwise (correctness rule vs. claims)

`verdict()` and `compare` use `np.array_equal(got[mask], expected[mask])`, which treats −0 and +0 as equal. Meanwhile `error_profile` records `fixed_cells_bit_identical` from int64 views.

**Failure scenario:** a gs3d candidate writes `-0.0` into a fixed cell. It passes, while the record says `fixed_cells_bit_identical: false`. The README says such cells "must be bit‑identical". The hook path copies the earlier #13 defect into new code.

**Fix:** compare `.view(np.int64)` (or `uint64`) in both paths, and add a signed‑zero test.

### 7. The evaluator fingerprint is incomplete and cached for the life of the process

- **Missing files:** `JUDGE_FILES` omits `post/final_batch.py`, `post/aa.py`, `prompt.py`, `prompts/*.md`, `rubric.yaml`, `bench_client.py`, `agents/mini.py` and `trial.py`. These decide selection, the prompt and step accounting.
- **Task files:** `task_sha256` takes only top‑level `.yaml`, `.py` and `.md` files, so a helper module the oracle imports from a subdirectory is not hashed.
- **Toolchain:** the compiler binary and SDK are identified only by a `--version` string.
- **Caching:** `evaluator_version` is cached with `lru_cache`, so a task edited during a long final‑batch process is misreported.

"Equal hashes mean an equal evaluator" is therefore not true.

**Fix:** hash the whole `akolbench/` package plus `prompts/` and `rubric.yaml`, rglob the task folder, and drop the cache (or key it on mtimes).

### 8. The determinism check reuses the exact hidden inputs

Two repeats on the same inputs (and the same `io` contents) cannot tell determinism from a candidate that caches by input content. A race that depends on the core count is not probed either (the second point is documented).

This is measurement‑only, but `determinism_bitwise_identical` may be used as a race indicator.

**Fix:** use a fresh case at the same sizes for repeats A and B, and keep the comparison against the hidden call as a separate field.

### 9. Smaller issues

- **Stop cost differs by thread count:** SIGSTOP plus `waitpid` is inside the interval, but the overhead subtracted is the single‑process baseline's. Stopping a many‑threaded candidate costs slightly more, a bias against threaded code on small workloads. It is negligible at about 1 s calls. Record the candidate's stop latency.
- **Workloads use fixed sizes:** a candidate can special‑case them. They are unscored and this is documented.
- **Retries run at the end of the batch:** the position‑in‑batch confound is not recorded. Store the actual execution index.
- **Command categories are crude:** `make` in a heredoc counts as a build, and running `julia` counts as a build. This is analysis only.
- **Code features are crude:** `force_inline` counts every `inline`, and `strip_comments` mishandles `#` inside Python strings. Also analysis only.
- **`PricedModel.query` forks the scaffold:** it re‑implements the mini 2.4 `query` (cost tracking, abort exceptions). A scaffold upgrade could silently diverge. Pin the version and add a test that compares against upstream behaviour.

### 10. Tests that do not test what they claim

- **Credential tests:** the hex canary cannot exercise defect 1.
- **`test_feedback_text_ignores_every_measurement`:** it strips only top‑level keys. New fields on hidden rows and on each repetition are never removed, so "feedback independent of measurements" is only partly checked.
- **`test_r1`:** it does not attack the new `io` directory.
- **`test_r3`:** most of its iterations are vacuous (see #3 above).
- **`test_r2_child_is_stopped…`:**
  - It patches `protocol.time.perf_counter`, which is the global `time.perf_counter`, so "clock" events come from every caller.
  - It sees only `killpg`. The `os.kill` SIGSTOP and the `waitpid` confirmation are never verified.
- **Regime in‑session score:** it is tested with one submission only (see defect 2).

## (3) Score

The critical timing and pathname defects are properly closed, and they are tested. Selection and budget logic are now sound. Measurement recording is extensive.

A careful senior reviewer would still not accept the harness for a CPU screening study after only minor fixes. The reasons:

- **Credential fragments:** the redactor misses fragments of real keys (defect 1).
- **Regime summaries:** "best" and time summaries for regime tasks are inconsistent with the score (defect 2).
- **Hook exceptions:** an oracle hook that raises gives the candidate free evaluations (defect 3).
- **Known oracle and calibration defects:** these remain open: #7, a shipped oracle that rejects its own starter loop; #8, SOL calibration crediting dead work; #13, term checks.
- **Noise floor:** the A/A estimate still understates between‑evaluation variance.

None of these is large. Together they are more than minor.

SCORE: 6/10