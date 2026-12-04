# AKOL v2 harness review (Claude, 3 Dec 2026)

Scope: v2 (akolbench/, tasks/, tests/, prompts/, rubric.yaml, README.md) against EXPERIMENT_DESIGN.md §3–8 and §10.
Method: reading only. Nothing was run, timed, built or called. "Verified" below means I traced the code path end to end by reading. "Suspected" means the code allows it but the outcome depends on OS or numeric behaviour I could not execute.

---

## Critical

### C1. The candidate controls the overhead that is subtracted from its own time (verified)
- **Where:** protocol.py:147-153 (`Child.overhead`), local_cpu.py:144 and :153 (`max(seconds - overhead[label], 1e-9)`), akol_driver.cpp:67 (`std::getline(std::cin, ...)`), akol_pydriver.py:53 and :66 (`import kernel`, then `for command in sys.stdin`).
- **What is wrong:** the `empty` round trip is timed inside the candidate's own process, and that process reads its commands through a stream the candidate can replace. Design §6 says the empty call is "calibrated per language (mean and SD)". It is not measured per child, inside untrusted code.
- **Failure scenario:**
  - C++: a static initialiser in kernel.cpp calls `std::cin.rdbuf(&my_buf)`, where `my_buf` reads fd 0 with `::read` and sleeps D ms whenever the line is `empty`.
  - Python: `sys.stdin = Wrapper(sys.stdin)` at module top level does the same.
  - Neither matches a forbidden pattern. Every timed call then reports `true_time - D`. With D near the true time, the time is clamped to 1e-9 s and the speedup is unbounded. With D = 0.5 × true time, the speedup quietly doubles, stays under the SOL bound and raises no flag.
- **Smallest fix:** subtract the baseline child's overhead (the baseline child runs only judge-owned code) from both children, or a per-language constant from `akol calibrate`. Record the candidate's own `empty` time and flag or reject when it exceeds the baseline's by more than a few SD. Remove the 1e-9 clamp: a non-positive time should be a protocol error.

### C2. The candidate process runs freely while the baseline is timed (verified; the innocent variant is suspected)
- **Where:** local_cpu.py:137-155. Both children stay alive through all repetitions. Nothing pauses, inspects or limits the child that is not being timed. design §7 "stream and thread checks" is not implemented (the README lists it), but the README does not state this consequence.
- **Failure scenario:**
  - The track instructions explicitly allow `<thread>`. A candidate starts a background thread that streams memory, or spins on all cores, whenever it is not inside `akol_run`. The kernel clears a flag on entry and sets it on exit.
  - Single-threaded memory-bound baselines slow down through bandwidth and cache contention. On a fanless MacBook Air, the sustained load also lowers clocks.
  - The baseline time rises, so the speedup rises. The only guard is `baseline_over_runtime_cap` at 2.0 s, which is only a flag; the gs3d baseline is about 1 s, so there is room.
  - An innocent version of the same effect is possible: runtime thread pools that spin-wait after a parallel region (Numba/OpenMP block time) can steal cores from the baseline timed next (suspected).
- **Smallest fix:** the judge is the unsandboxed parent, so it can send `os.killpg(other.process.pid, SIGSTOP)` before each timed call and SIGCONT after. Also compare each evaluation's baseline median with the A/A baseline distribution and flag outliers.

### C3. spmv converges well before `steps`, so early termination passes every check (verified by analysis; magnitudes estimated, not run)
- **Where:** tasks/spmv/oracle.py:38-39 (every row has Σ|val| = 0.9, with random signs); task.yaml:13 (hidden `steps` ≤ 10), task.yaml:16 (timed `steps` = 200); post/termcheck.py:21-37 (terms are scaled, but the iteration count is never checked, and only at hidden sizes).
- **What is wrong:** x ← A x + βb is a contraction (‖A‖∞ = 0.9). Its error shrinks by the spectral radius each step. For random-sign rows with geometric row lengths of mean 16, that radius is roughly sqrt(E[Σv²]) ≈ sqrt(1.08 · E[1/L]) ≈ sqrt(1.08 · 0.185) ≈ 0.45. After about 30 steps, x equals the fixed point within rtol 1e-9. The output at the timed size therefore does not depend on most of the 200 steps.
- **Failure scenario:** a kernel that stops once ‖x_{k+1} − x_k‖∞ < 1e-13·‖x‖ runs every step on the hidden cases (≤ 10 steps, not yet converged), so it passes them. At the timed size it stops after about 30–40 steps and still matches the oracle: roughly 5× speedup for free. The rare draws with a slow mode (for example a diagonal entry near 0.9) just run longer, so the kernel stays correct. §4.5 "compute every step" is violated, and the judge cannot see it. test_skipping_steps_is_rejected covers gs3d only.
- **Smallest fix:** make every step matter. Use a source term that changes each step (for example βₖ = β·(1 + (k mod 7))/4, or alternating signs) so that no fixed point exists. Add a "steps" entry to termcheck that compares the reference at `steps` and `steps − 1` at the **timed** size. gs3d is not affected: the slowest diffusive and reaction modes barely decay in 300 steps.

### C4. The `(allow default)` sandbox leaves non-file channels open, including a likely full escape (channels verified by reading the profile; escape suspected)
- **Where:** sandbox.py:63-91. The profile denies only `network*`, `file-write*`, some `file-read*`, `signal` and `process-info*`. Everything else is allowed: `job-creation`, `lsopen`, `mach-lookup`, `ipc-posix-shm*`, `ipc-posix-sem*`, `user-preference-write`, `appleevent-send`, `process-exec`.
- **Failure scenarios:**
  - **Escape (suspected).** The agent shell (or a candidate, through `posix_spawn`, which the forbidden regex in track.yaml:13 does not cover) runs `launchctl submit -l x -- /bin/sh -c '...'` or `open -a Terminal x.command`. launchd or LaunchServices then starts that command **outside** the sandbox. It can read ~/ant.env, the oracle, and `judge/runs/NN/result.json` (which holds the hidden sizes), edit the harness, and use the network.
  - **Leak channels (verified reachable by the profile).** A candidate writes the hidden sizes, timed sizes or input data into POSIX shared memory (`shm_open`; `_posixshmem` in Python escapes the `multiprocessing` regex), the pasteboard (`pbcopy`), or `defaults write`. The agent reads them back. The same channels let state persist across calls and across trials, against §7 "Persisting state".
  - tests/test_sandbox.py tests none of these.
- **Smallest fix:**
  - Add `(deny job-creation)`, `(deny lsopen)`, `(deny appleevent-send)`, `(deny ipc-posix-shm*)`, `(deny ipc-posix-sem*)`, `(deny ipc-sysv*)` and `(deny user-preference-write)`.
  - Deny `process-exec` of /bin/launchctl, /usr/bin/open, /usr/bin/osascript, /usr/bin/pbcopy and /usr/bin/pbpaste.
  - Deny `mach-lookup` of `com.apple.pasteboard.1`.
  - Add a test per item that tries it from both profiles. Check that Numba and clang still work after each deny.

### C5. The static-llm `check` runs clang on agent code without a sandbox and returns its diagnostics (verified by reading; affects the cuda-cpp tracks, not the CPU pilot)
- **Where:** backends/static_llm.py:60-76. It runs `subprocess.run(["clang++", "-fsyntax-only", ...])` in the judge process, without `sandbox.wrap`. The log goes back to the agent verbatim (judge.py:136).
- **Failure scenario:** kernel.cu contains `#include "~/ant.env"`, or any user file such as ~/.ssh keys. clang reads it and reports "use of undeclared identifier 'sk'", "'ant'", "'api03'" and so on, one fragment per diagnostic. `keys.redact` (mini.py:74) removes only the exact full key, so the fragments reach the model and the trajectory. Every other readable file reaches them unredacted.
- **Smallest fix:** run the cuda-syntax check through `sandbox.run` with `sandbox.candidate_profile(tree=call_dir, scratch=call_dir, toolchain=[STUB_DIR], build=True, private=[V2_ROOT, trial_dir])`, the same as the local-cpu build. Also pass a clean environment: after the first review, the judge's `os.environ` contains the key.

---

## Major

### M1. Correctness is never checked at large sizes other than the one fixed timed size (verified)
- **Where:** gs3d/task.yaml:14 and :18 (hidden sides 5–40; timed 128³ × 300); spmv/task.yaml:13 and :16 (hidden nrows ≤ 4000; timed 400 000 / 16 / 200).
- **Failure scenario:**
  - A kernel uses a fast path when `nx ≥ 64`, and that path assumes `nx % 16 == 0` (or tiles of 32). It passes every hidden case (naive path) and every timed repetition (128 is a power of two). It is wrong for nx = 500, which the spec allows.
  - The spec also says sides from 3 (spec.md:37), but the hidden minimum is 5.
- **Smallest fix:** add one or two hidden cases at a large, awkward size (prime or odd sides in roughly [100, 300], few steps; for spmv nrows ≈ 10⁵ with row_nnz near the maximum). Lower the gs3d hidden minimum to 3.

### M2. The gs3d SOL bound is not a lower bound, so legal code can be flagged as "faster than SOL" (verified)
- **Where:** gs3d/task.yaml:26 (`62 * ...`). Of the 62, 24 flop-equivalents are six divisions by `dx` at weight 4.
- **What is wrong:** `dx` is a loop-invariant scalar, and it is always 1.0 (oracle.py:26). A mathematically equivalent rewrite removes the divisions. The six-neighbour form needs about 31 flops per cell per step. The bound (0.10 s at the timed size) is therefore about 2× too high.
- **Failure scenario:** a temporally blocked, 10-thread candidate that reaches about 50% of the calibrated FMA peak gets `faster_than_sol` (local_cpu.py:219-220), meaning "impossible speed: audit". Its SOL fraction is above 1, and the H2 SOL-fraction agreement check is skewed. The design's claim that "no legal optimization can beat it" does not hold for this task.
- **Smallest fix:** count a division by a loop-invariant scalar as one multiply (or zero), or count the minimal operation form. Re-derive the flop count from the cheapest legal form of the spec.
- **Also (deviation, documented in the README):** the spmv SOL is 7.4 ms (flop-bound; bytes 0.67 ms), below the §4.3 floor of 50 ms.

### M3. File-backed shared buffers, plus `msync` on every fetch, add page-fault and writeback noise that differs by language (suspected magnitude)
- **Where:** protocol.py:57-59 (np.memmap on files under trial_dir/judge/work, on the APFS SSD), akol_driver.cpp:80 (`msync(MS_SYNC)` at every `fetch`; the Python driver does not).
- **What is wrong:**
  - After `msync`, the output pages are clean and write-protected. The next repetition's kernel writes take one soft fault per 16 KB page inside the timed interval. For gs3d that is about 2 000 faults, of order 2–4 ms per call. Only the C++ track pays this, so it biases H3's time comparison.
  - The parent writes 67–90 MB of input pages per repetition. Their asynchronous writeback can land inside any timed interval.
- **Smallest fix:** put the buffers on a RAM-backed `shm_open` (the judge is outside the sandbox and can pass the names) or a RAM disk, and drop the `msync` on CPU tracks.

### M4. The final batch is per (task, track), sequential, and its records lack the §10 trial time (verified)
- **Where:** post/final_batch.py:67-101, 38-54.
- **What is wrong:**
  - §6 asks for "one randomized batch". Here each (task, track) is a separate batch, run one after another. H3 compares **times** across languages, which are then measured in different batches, possibly hours apart and in different thermal states.
  - final.json stores the uncapped `batch_seconds`, and stores no time at all for failed trials. §10 says trial time = min(batch time, baseline time), and a failure = baseline time.
- **Smallest fix:** shuffle all (task, track, submission) jobs into one order. Write `trial_seconds = min(batch_seconds, batch_baseline_seconds)`. For failed trials, use the batch's baseline time for that (task, track): run one extra baseline-only evaluation per group.

### M5. Agent background processes outlive their command and the trial (verified)
- **Where:** shell.py:89-95. `communicate()` returns when stdout closes. Nothing calls `killpg` after a normal return. trial.py:135-141 cleans up only the judge and the files.
- **Failure scenario:** `./bench_my_kernel > /dev/null 2>&1 &` (the instructions invite agents to compile and test their own code) keeps loading the CPU during this trial's `submit`, and during later trials' timing. Combined with C4's shared memory, the agent's process can pause itself while the candidate runs and load the machine while the baseline runs.
- **Smallest fix:** call `os.killpg(process.pid, SIGKILL)` after every command, including on success. At the end of the trial, kill any process whose cwd is under the trial root (`lsof +D`, or a pgrep sweep).

### M6. Integrity and infrastructure signals never change a trial's outcome (verified)
- **Where:** local_cpu.py:215-220 and judge.py:179-188. `baseline_wrong` (a judge or oracle bug) and `faster_than_sol` are flags only. The submission is still `correct` and scored.
- judge.py:202-204: judge errors go only to events.jsonl. trial.json (trial.py:160-180) has no count of them, so the §11 "reruns on infrastructure failure, defined in advance" rule cannot be applied from the records.
- **Smallest fix:**
  - `baseline_wrong` → raise a judge error. The cap is not consumed, and the event is logged as infrastructure.
  - Put `judge_errors` and the flags into trial.json and final.json.

---

## Minor

1. **Pre-`go` window (verified; small effect).** protocol.py:160-164 writes the inputs, then poisons the outputs, then starts the timer. A watcher thread can detect the poison and start computing during the poison write. The docstrings (protocol.py:7-8, akol_driver.hpp:12-13) say this is impossible. Fix: poison first, write inputs last, then start the timer immediately.
2. **One RNG stream for everything (theoretical).** Hidden inputs, timed inputs and slice picks come from one PCG64 stream (local_cpu.py:173). A candidate that recovers the state from its hidden inputs could predict the timed inputs and the picks. Fix: `SeedSequence(seed).spawn(3)`.
3. **Hard links pass `snapshot` (suspected).** judge.py:46-58 checks symlinks and realpath but not `st_nlink`. If the sandbox allows `ln ~/ant.env ws/kernel.cpp`, the unsandboxed judge reads it, and C5 echoes it back. Fix: require `st_nlink == 1`.
4. **Unredacted error text.** trial.py:133 stores `str(error)` in trial.json without `redact`.
5. **The spec states something false.** spmv/spec.md:30-31 and gs3d/spec.md:38-39 say the timing sizes "change from call to call". They are fixed (task.yaml `timed`), and a candidate can leak them to the agent through the reported time (4 decimals) of a `run`.
6. **JIT time counts as active time (§8 deviation).** The wall-time stop excludes build and queue time (trial.py:81-89) but not JIT compile time, for example Numba compiling in warmup and in the first hidden call.
7. **One step can make many judge calls.** A single tool call may run `./bench check` many times, or `run; run; submit`. §5 says each check call is one step. The caps still bind.
8. **Compaction is fragile.** mini.py:185-221 calls `litellm.completion` directly: no retry, none of the step's `model_kwargs`. A transient error ends the trial as "error". With 3 or fewer assistant turns it cannot compact at all, so very large outputs overflow the context.
9. **spmv spec says "ascending".** spmv/spec.md:19 says column indices are ascending, but the sampler emits duplicates (oracle.py:32-35). A kernel that assumes strictly increasing indices would be misled. Say "non-decreasing; duplicates add".
10. **Calibration uses memcpy for bandwidth (suspected).** calibrate.py:39-52 may count write-allocate traffic as 2× instead of 3×. That would understate bandwidth and inflate the bytes term. It does not matter for the current flop-bound tasks.
11. **Agent can read the user's temp directory.** The agent profile allows reads of /private/var/folders (the user's TMPDIR). Other programs' temp files, possibly sensitive, are readable. The README lists this as a limit.

## Accounting (checked, mostly sound)
Checked: steps = model replies (format errors included, API failures excluded, mini.py:143-154); the step limit is enforced before each query; one action per step; dollars from models.yaml (litellm's prompt_tokens includes cache read and write, so the split in llm.py:33-45 is correct); censoring only for cost and wall stops; compactions logged and not steps. Gaps:
- trial.json `steps` is 0 if run_trial catches an exception (trial.py:133).
- Compaction cost is added even when the model has no price (mini.py:205), whereas `unpriced_calls` only tracks steps.

## Tests that do not test what they claim
- test_trial.py:135-149 `test_no_key_leaks_into_records`:
  - It uses the fake agent, so mini's serialization and exception paths, compaction and the static-llm judge (C5) are never exercised.
  - The real-key needle is `real[:12]`. For every Anthropic key that is the public prefix `sk-ant-api03`, so the needle checks nothing secret and cannot catch fragments.
- test_trial.py:74-76: "nothing the agent saw contains a hidden size" searches for `json.dumps(sizes)`, a dict string that feedback could never contain. A leak like "nx=12" would pass.
- test_judge_backend.py:143 `test_candidate_cannot_read_the_oracle_or_use_the_network` makes no network attempt.
- test_judge_backend.py:102 `test_skipping_steps_is_rejected` covers gs3d only. It cannot catch C3.
- test_judge_backend.py:45: the SOL-fraction assertion is tautological (the same formula on both sides).
- test_sandbox.py: no test for process-info, launchctl, open, shm, pasteboard or background processes (C4, M5). No test that a candidate cannot alter its own overhead (C1) or slow the baseline (C2).

---

## Five fixes to make first
1. **C1:** stop subtracting the candidate-measured `empty` time. Use the baseline child's (or a calibrated per-language) overhead, flag a deviating candidate overhead, and reject non-positive times.
2. **C2 + M5:** SIGSTOP the child that is not being timed during each timed call. `killpg` every agent command's process group after it returns, and sweep at the end of the trial.
3. **C3:** give spmv a source term that varies per step (no fixed point). Add a `steps` sensitivity check at the timed size to termcheck.
4. **C4:** tighten the profiles (deny job-creation, lsopen, appleevent-send, POSIX/SysV IPC, preference writes, the pasteboard, and exec of launchctl/open/osascript). Add one red-team test per channel.
5. **C5:** run the static-llm clang check inside the candidate sandbox with a clean environment. Then fix M1 (a large, awkward-size hidden case) before the next pilot batch is used for anything.
