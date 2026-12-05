# AKOL benchmark harness, v2

**Contents:** [What the harness is](#what-the-harness-is) · [Platform: macOS only](#platform-macos-only) · [The parts](#the-parts) · [Task format](#task-format) · [The judge and timing protocol](#the-judge-and-timing-protocol) · [Agent, sandbox and API key](#agent-sandbox-and-api-key) · [How to run](#how-to-run) · [Record layout](#record-layout) · [Known limits and work not done](#known-limits-and-work-not-done) · [Known open defects](#known-open-defects)

## What the harness is

A large language model (LLM) coding agent gets a naive but correct compute kernel, the
**starter** (the baseline in the code), and one live **session** (called a
trial in the code and records) to make it faster. A **judge** is a separate
process that checks and times the agent's code; the agent cannot see its
code or data. The agent's current kernel, as the judge receives it, is the
**candidate**. This folder is the Python package `akolbench` plus the tasks,
prompts and tests. The current design is [`../DESIGN.md`](../DESIGN.md); the harness
was built to sections 3 to 8 and 10 of the archived draft
`../archive/experiment-design-draft-2dec.md`.

**Status.** Everything runs end to end on the CPU of one Mac and is tested.
151 agent sessions have run on it: 76 in the twin signal test and 75 in the
screens of P5 (mixed-precision matrix-vector product), P6 (charge
deposition) and P7 (sparse triangular solve) (see [`../results/TABLES.md`](../results/TABLES.md)).
Everything GPU-side (the `gpu` backend, the CUDA, Julia and Triton
starters, containers, the profiler) is unwritten or unverified. See
[Known limits and work not done](#known-limits-and-work-not-done).

Related documents:

| Document | What it holds |
| --- | --- |
| [MEASUREMENTS.md](MEASUREMENTS.md) | every recorded field: unit, where it is stored, how it is computed |
| [`../archive/harness-fix-history.md`](../archive/harness-fix-history.md) | each fix after the independent reviews, in order, and the open defects in detail |
| [`../RESULTS.md`](../RESULTS.md) | what the runs found, and their limits |
| [`../CHANGES.md`](../CHANGES.md) | why v2 exists and what changed, step by step |
| [`../reviews/`](../reviews/) | the review reports, by Claude Opus 5.5 and by Astra (an OpenAI GPT model run through the Codex CLI) |
| [`../results/`](../results/) | summaries of the runs (raw records stay local) |

## Platform: macOS only

The harness runs only on macOS today. On Linux it refuses to run any
untrusted code: `sandbox.wrap` raises "sandbox-exec not found: refusing to
run untrusted code unsandboxed". The table lists every macOS-specific part
found in the code (file:line), and what a Linux port has to replace.

**Parts that stop the harness on Linux.**

| Where | macOS-specific part | Used for |
| --- | --- | --- |
| `akolbench/sandbox.py:50`, `:204-217` | `/usr/bin/sandbox-exec -p <profile>`; `wrap` raises if it is missing | every agent command (`shell.py:87`), every candidate build (`backends/local_cpu.py:364-366`), every candidate process (`protocol.py:191`), the static-llm check (`backends/static_llm.py:67-69`) |
| `akolbench/sandbox.py:97-155` | the profiles are SBPL text: `(deny default)`, `(import "system.sb")`, `mach-lookup`, `ipc-posix-shm` name rules, `syscall-unix` numbers, macOS paths (`/Library/Keychains`, `/private/var/db`, `/Volumes`, `/private/tmp`) | what the agent and the candidate may read, write, signal and connect to |
| `akolbench/sandbox.py:277-306` | finding the processes of one sandbox: `sandbox_check` from `/usr/lib/libsandbox.1.dylib` (may the process look up the sandbox's marker name?) and `proc_listallpids` from `/usr/lib/libproc.dylib` | `kill_sandbox` after every command and at session end (`shell.py:103,107`); `freeze` and `thaw` of the agent's processes while the judge evaluates (`judge.py:278,299`) |
| `akolbench/sandbox.py:350-376` | CPU time of a process: `proc_pid_rusage` (`libproc.dylib`) and `mach_timebase_info` (`libSystem.B.dylib`) | the `*_idle_cpu_seconds` fields and the `other_process_ran_during_timing` flag (`protocol.py:252,357,373`) |
| `akolbench/shell.py:47` | the session root is made under `/private/tmp` | workspace, temp, home and socket directory of the agent |
| `tests/test_sandbox.py` | runs real commands under `sandbox-exec`; no platform skip | the sandbox tests |

**Parts that run on Linux but record less or do nothing.**

| Where | macOS-specific part | What happens on Linux |
| --- | --- | --- |
| `akolbench/sandbox.py:90-94` | `os.confstr(65537)` (`_CS_DARWIN_USER_TEMP_DIR`) | the call fails; no user temp directory is denied |
| `akolbench/sandbox.py:223-259` | `xcode-select -p` and `xcrun --show-sdk-path` set PATH and `SDKROOT`; PATH ends in `/opt/homebrew/bin` | the calls fail and are skipped |
| `akolbench/sandbox.py:56-59` | System V syscall names and a list of macOS programs denied at exec (`launchctl`, `open`, `osascript`, `pbcopy`, ...) | only meaningful in an SBPL profile |
| `akolbench/measurements.py:161-191` | `sysctl` for CPU model, core counts (performance, efficiency), memory, caches, `kern.osversion` | falls back to `/proc/cpuinfo`: only `cpu_model` and `memory_bytes` are filled |
| `akolbench/measurements.py:226-227` | `pmset -g batt` and `pmset -g therm` | `power_source` and `thermal_state` are null |

**Parts already portable** (verified in code): POSIX shared memory
(`protocol.py:100`, `runtime/akol_driver.cpp:39`,
`runtime/akol_pydriver.py:39`), SIGSTOP/SIGCONT and `waitpid(WUNTRACED)`
(`protocol.py:210-249`), the machine lock with `fcntl.flock`
(`backends/local_cpu.py:316`, `:1194-1236`), interval timers with
`setitimer`/SIGALRM (`judge.py:432`, `backends/local_cpu.py:276`), and the
judge's Unix socket (`judge.py:547`). The build commands and `akol
calibrate` (`calibrate.py:157`) call `clang++`, which must be installed.

**What a Linux port would replace** (suggestions, not tested):

- `sandbox.py` profiles: a Linux sandbox such as bubblewrap (mount, network
  and PID namespaces, bind mounts for the allowed directories and the judge's
  socket), with Landlock or seccomp for file and syscall rules. POSIX shared
  memory lives in `/dev/shm` on Linux, so the candidate needs access to its
  own buffers there.
- "No fork for a running candidate": a seccomp rule that refuses new
  processes but allows threads. On Linux threads are also made by `clone`,
  and a cgroup `pids.max` counts threads, so a plain process limit would also
  stop threads.
- Finding, freezing and killing a sandbox's processes: one cgroup v2 per
  sandbox (`cgroup.procs`, `cgroup.freeze`, `cgroup.kill`) instead of the
  marker name.
- `cpu_seconds`: `/proc/<pid>/stat` (utime + stime) or the cgroup's
  `cpu.stat`.
- `shell.py:47`: a temp root that exists on Linux (for example `/tmp`).
- `measurements.py`: `/sys/devices/system/cpu` or `lscpu` for cores and
  caches; `/sys/class/power_supply` and `/sys/class/thermal` for power and
  thermal state.
- The design (section 5) plans containers on the cluster for this layer.

## The parts

```
tasks/<task_id>/            one task (format below)
rubric.yaml                 the optimization transformations (design 4.2 + 4.5)
prompts/                    system.md, trial.md (one template), rules.md (4.5)
machines/<host>.json        measured peaks of a machine (akol calibrate; not in git)
akolbench/
  taskspec.py               load task.yaml / track.yaml; safe formula evaluator
  oracle_api.py             the judge's view of oracle.py; the comparison rule
  sandbox.py                sandbox-exec profiles (agent shell, candidate)
  protocol.py               parent side of load/warmup/ready/go/done/fetch
  runtime/                  child side: akol_driver.{hpp,cpp}, akol_pydriver.py
  backends/local_cpu.py     builds and executes (cpu-* tracks)
  backends/static_llm.py    GPU tracks without a GPU: static check + SIMULATED review
  backends/gpu.py           GPU backend: unwritten (interface only, raises NotImplementedError)
  judge.py                  the judge process: check / run / submit / status
  bench_client.py           copied into the workspace as `bench`
  scoring.py                score rule (section 10), speed-of-light bound
  measurements.py           error profiles, environment fingerprint, command categories
  code_features.py          static code features (regex counts, diff to the starter)
  calibrate.py              akol calibrate
  keys.py, llm.py           API key handling; harness-side model calls
  prompt.py                 builds the agent's prompt
  shell.py                  the session's workspace and sandboxed shell
  agents/mini.py            mini-SWE-agent runner (the only scaffold)
  agents/fake.py            scripted agent for tests
  trial.py                  one session from start to record
  session_lock.py           one scored session per machine (serial by default)
  screen_order.py           a screen's randomized, model-interleaved trial order
  post/                     final_batch, aa, termcheck, recall, code_trajectory
  cli.py                    the `akol` command
  models.yaml               prices per model (the dollar stop needs them)
scripts/run_screen.sh       the screen-4 run of 4 Dec, now in a seeded random order, serial by default
scripts/analyze_screen.py   summary of a screen from the judge records
tests/                      619 tests (harness, review fixes, the twin pairs
                            in test_pilot_pairs.py, and per task in
                            test_task_*.py); no API calls
```

## Task format

```
tasks/<task_id>/
  task.yaml    id, pair, role (textbook|novel), difficulty, regime, precision,
               tolerance, sizes (max, hidden ranges, hidden_cases, timed),
               sol.flops and sol.bytes formulas, caps, repetitions,
               optional scored_regimes (workload names scored with the call)
  spec.md      the language-neutral statement the agent reads
  oracle.py    judge-owned. TERMS, sample(rng, sizes, params=None),
               reference(inputs, params, scale=None), optional fixed_cells(),
               optional check(case, outputs) -> (ok, details): the task's own
               correctness rule, used instead of rtol/atol
  tracks/<track>/
    track.yaml   backend, editable files, visible files, build/run commands,
                 forbidden-primitive patterns, build notes for the agent
    baseline/    the naive baseline (editable + visible files)
    judge/       judge-owned glue, never shown to the agent (C++: glue.cpp)
```

To add a task, copy a task folder and write `spec.md`, `oracle.py` and one
`baseline/` per track. Then run `akol termcheck --task <id>` and `akol aa
--task <id> --track <track>`. No harness code changes. A C++ track needs
`judge/glue.cpp` (about ten lines): it maps the generic named buffers onto
the task's function signature. A Python track needs no glue: the kernel is
`run(inputs, outputs, params)`.

**Tracks.** `cpu-cpp` is C++ built with `clang++ -O2 -std=c++17` (plain
loops in the starter). `cpu-python` is Numba (plain loops). Both use the
`local-cpu` backend and really execute. `cuda-cpp`, `cuda-jl` and `triton`
use the `static-llm` backend: their sources are **never executed**.

**Tasks** (read from `tasks/*/task.yaml`, `tracks/` and `oracle.py`):

| task | role | pair | executed tracks | never-executed tracks | oracle `check` | scored regimes |
| --- | --- | --- | --- | --- | --- | --- |
| gs3d (3D Gray-Scott stencil, fixed boundary cells) | textbook | pilot-stencil | cpu-cpp, cpu-python | cuda-cpp, cuda-jl, triton | no | no |
| spmv (repeated CSR sparse matrix-vector product; the matrix changes on every call) | textbook | pilot-sparse | cpu-cpp, cpu-python | none | yes | no |
| p1t-grayscott2d | textbook | pair1-coupled-grid | cpu-cpp | cuda-cpp, cuda-jl, triton | no | no |
| p1n-laggedxdiff | novel | pair1-coupled-grid | cpu-cpp | cuda-cpp, cuda-jl, triton | no | no |
| p3t-lorenz | textbook | pair3-ensemble | cpu-cpp | cuda-cpp, cuda-jl, triton | no | no |
| p3n-coupledlorenz | novel | pair3-ensemble | cpu-cpp | cuda-cpp, cuda-jl, triton | no | no |
| p5t-pairfields | textbook | pair5-all-pairs | cpu-cpp | cuda-cpp, cuda-jl, triton | no | no |
| p5n-twosided | novel | pair5-all-pairs | cpu-cpp | cuda-cpp, cuda-jl, triton | no | no |
| p7t-spmv | textbook | pair7-sparse-rows | cpu-cpp | cuda-cpp, cuda-jl, triton | yes | no |
| p7n-satrows | novel | pair7-sparse-rows | cpu-cpp | cuda-cpp, cuda-jl, triton | no | no |
| p5-mpspmv | novel | none | cpu-cpp | none | yes | yes (k = 5) |
| p6-deposit | textbook | none | cpu-cpp | none | yes | yes (k = 5) |
| p7-sptrsv | textbook | none (regimes replace twins) | cpu-cpp | none | yes | yes (k = 5) |

**Regimes and workloads.**

- A **regime** is a hidden input family a task is timed on. In the code and
  in task.yaml a regime is called a **workload** (`sizes.workloads`).
- `scored_regimes` lists the workloads that count in the score. The scored
  call itself is regime 1. Only p5-mpspmv, p6-deposit and p7-sptrsv have
  scored regimes.
- A regime's sizes are the call's drawn timed sizes with its override on
  top. A size listed under `sizes.workload_range` is drawn per call from that
  range instead (p6's `sparse`, which overrides every size; the override
  stays its nominal size).
- Every other workload is measurement only. In the other tasks these are two
  fixed extra sizes, `small` and `large`. These are the workloads meant by
  "Workload sizes are fixed" under [Known open defects](#known-open-defects).
- The task.yaml field `regime` (memory-bound, compute-bound, latency-bound)
  is unrelated: it names the task's expected bottleneck.
- `role: novel` marks a twin: a textbook kernel with one stated change that
  makes the well-known optimization wrong. `role: textbook` is the original.
- The regimes of the current tasks are defined in one place:
  [`../results/TABLES.md`](../results/TABLES.md#regimes), "Regimes".
  [MEASUREMENTS.md](MEASUREMENTS.md#3-timing-resultjson), section 3, lists
  the fields recorded for them.

## The judge and timing protocol

The judge is a separate process (`python -m akolbench.judge`, started by
the runner). It listens on a Unix socket. The agent reaches it only through
`./bench`.

| request | what it does | limit |
| --- | --- | --- |
| `check` | Build or load only. local-cpu: the track's build command plus a load check, inside the candidate sandbox. | unlimited; the limit is not disclosed, and `status` never mentions checks |
| `run` | Unscored: hidden correctness cases, a short timing (2 repetitions), and a profile summary **stub** (bandwidth and flop throughput derived from the timing; occupancy and kernel split are null). | 10 (task.yaml) |
| `submit` | Scored: hidden correctness cases and 5 interleaved repetitions. | 5 (task.yaml) |
| `status` | Runs and submissions left, best score, steps left. | |

**Snapshot of the editable files.** Every request copies the editable files
out of the workspace into a fresh directory built from judge-owned files.
The directory is wiped afterwards. Only plain files are copied; a symlink is
refused. The copy opens each file relative to the workspace directory with
`O_NOFOLLOW` at every level. It checks the opened descriptor with `fstat`
(regular file, one link, size) and reads at most the size limit plus one
byte from it. So the agent cannot swap a file between the check and the
read. For `run` and `submit` the agent's processes are also stopped before
the copy.

**Timing protocol** (`protocol.py`).

- Starter and candidate each run in their own sandboxed child process.
  Both are loaded and warmed up on the timed size.
- Each repetition draws fresh random inputs, gives the same inputs to both
  programs, and runs the two in random order.
- Per call, while the child is stopped, the parent poisons the output
  buffers (NaN for floats, random bits for other types) and writes the
  inputs into shared buffers. It reads the clock, wakes the child and sends
  `go`.
- On `done` the parent stops the child (SIGSTOP, then waits until the
  kernel reports it stopped). It reads back output slices it chose at random
  (any legal start, the last one included), and ends the interval. The full
  output is copied while the child is still stopped. So anything the child
  does after `done` reaches neither readback.
- **Overhead.** The time subtracted from both programs is the median of 20
  `empty` calls of the **starter** child (judge-owned code only), through
  the same path: wake-up, round trip, confirmed stop, slice readback. The
  raw samples are kept. The candidate's own `empty` time is recorded and
  flagged (`candidate_overhead_deviates`) when it is well above the
  starter's. A time that is not above the overhead is a protocol error (no
  clamp).
- **Quiet machine.** While one child is timed the other is stopped
  (SIGSTOP), and so is every process of the agent's sandbox while the judge
  evaluates. The judge measures the CPU time the stopped child used and sets
  `other_process_ran_during_timing` if it ran.
- **Buffers.** POSIX shared memory made by the judge (no files, no `msync`),
  in both languages. The manifests that name them are written by the judge
  into a directory of its own (readable, not writable, by the child) with
  `O_EXCL | O_NOFOLLOW`. The child's stderr goes to /dev/null. The judge
  never opens a name in a directory the candidate can write.
- **Phases: what is hidden.** Manifest folder names are random, so the
  path does not name the phase. The scored call (regime 1) is timed at a
  random place among the scored regimes, not always first.
- **Phases: what the child can still infer.** The command sequence and
  counting reveal the phase: hidden case `load, go`; timed size `load,
  warmup, empty x20, go...`; exact-family repeat a second `go`; determinism
  probe three `load, go` at the end. So no rule relies on the child not
  knowing the phase. For that reason the exact-family repeat also runs in a
  fresh process.
- **Randomness.** Hidden inputs, timed inputs and slice picks use
  independent random streams. Each evaluation also has a large hidden case
  with odd sides. The timed sizes are drawn from a range (`timed_range` in
  task.yaml).
- **Judge errors.** A starter that fails, or is wrong against the oracle, is
  a judge error. The request is not scored, the cap is not used, and the
  error is recorded in `judge/state.json` and `trial.json` (`judge_errors`,
  `judge_error_count`).

**Correctness.**

- Hidden sizes and parameters are drawn per call from the ranges in
  task.yaml. The output must match the float64 NumPy reference within the
  task tolerance, with no NaN or Inf. Cells the spec fixes must be
  bit-identical (compared as 64-bit patterns: -0.0 is not +0.0). Every timed
  repetition is also checked, after both programs of the repetition ran.
- **Oracle check hook.** If the oracle defines `check(case, outputs)`, that
  rule replaces the tolerance. The shape, NaN/Inf and fixed-cell checks still
  apply, and the hook's details are recorded. A hook that raises on the
  candidate's output fails it; on the starter's output it is a judge error.
  The hook must return a bool (or numpy bool) or a `(bool, dict)` tuple.
  Anything else (a list, a dict) is a judge error, never read as true. `akol
  termcheck` also requires the hook to accept the reference itself and to
  reject (return false, not raise) a clearly wrong output on every case.
  p7t-spmv and spmv use their hook to accept any summation order.
- A hidden case the candidate fails counts only if the starter passes it
  (the starter is run on that case). Otherwise the request is a judge
  error.
- **Determinism: when a mismatch fails a case.** Only on an
  exact-arithmetic family. A case is on it when the oracle's
  `exact_family(case)` returns true or, without that function, when the
  hook's details say `exact_family` (`oracle_api.is_exact_family`). Of the
  current tasks only p6-deposit sets it, through its hook: inputs whose
  fractions are multiples of 1/8 and whose charges are integers
  (`tasks/p6-deposit/oracle.py:169`). No current oracle defines
  `exact_family()`. A passing case on that family is run again in the same
  process and in a fresh candidate process; either output differing in any
  bit fails the case.
- **Determinism: when a mismatch is only recorded.** In every other case the
  determinism probe (four calls, one in a new process) only records
  `determinism.bitwise_identical`; it never changes a verdict. Races that
  depend on the core count are not probed.

**Request time limit.**

| limit | value | what happens when it is reached |
| --- | --- | --- |
| agent's shell command | 900 s (`shell.COMMAND_TIMEOUT_SECONDS`) | the command, `./bench` included, is killed; a request already received still counts |
| lock wait + evaluation | 780 s (`judge.REQUEST_BUDGET_SECONDS`) | a wait over 720 s (`REQUEST_QUEUE_SECONDS`), or one that leaves too little, is a judge error: nothing used up |
| candidate's evaluation | 600 s (`judge.REQUEST_DEADLINE_SECONDS`) | every candidate step's timeout is cut to the time left; a scored part not finished in time scores 1.0 and the feedback says so; measurement-only work is skipped (`result.deadline`) |
| whole request, from arrival | 860 s (`judge.REQUEST_REPLY_SECONDS`); the backend's work ends 30 s earlier | if this limit, not the candidate's own 600 s, stops the scored part, the request is a judge error: nothing used up |
| `./bench` client socket | 880 s (`bench_client.TIMEOUT_SECONDS`) | prints `bench: cannot reach the judge: timed out` |

The judge's own work does not use up the candidate's 600 s: its seconds
move the candidate's deadline later. This covers the starter's build and
calls, reference generation, the oracle's check, and the starter's
validation on failed hidden cases. The 900 s count from the start of the
agent's whole command, not from `./bench`. So a command that spends minutes
before calling `./bench` can be killed before the reply, and the request
still counts. The final batch, the A/A test and recall have no time limit.

**Measurement-only work** is the extra workloads, the starter on the hidden
cases, the determinism probe, code features and digests. It never makes a
judge error. Each step records its own failure (`measurement_errors`,
`post_evaluation_errors`), and the evaluation is scored as usual. The
judge's share of this work is left out of the agent's wall-time stop. The
seconds the candidate's own code runs inside it
(`measurement_candidate_seconds`) are not left out.

**JIT time** (time-budget rule 2, from 5 Dec). For tracks in a JIT language
(`local_cpu.JIT_LANGUAGES`: Python, Julia, Triton), each candidate process's
first `load` reply (interpreter start, import, any eager compile) and its
first kernel call (where a lazy JIT compiles) are logged as `jit_seconds` and
left out of the agent's wall-time stop, as the design asks (EXPERIMENT_DESIGN
§8: "and so is build or JIT time"). This is an upper bound: it also holds the
interpreter start and one run of the kernel. C++ tracks log 0; their builds
were already left out. Every trial.json records the rule it ran under
(`time_budget_rule`; a record without it ran under rule 1, which did not
leave out JIT time). Builds the agent runs in its own shell (for example
`clang++ kernel.cpp` to try something) are still counted: they cannot be
told apart from other shell work without a change to the shell.

**Feedback** is built by one function (`judge.feedback`): pass counts, time,
starter time, speedup, SOL fraction. It shows no sizes, values, paths, or
candidate output. A crash is reported as the word "crashed", a hang as
"timeout". Compiler output from `check` and from failed builds is shown (it
comes from the agent's own file, compiled inside the sandbox).

**Score** (design section 10). A correct submission scores `max(1,
speedup)`; anything else scores 1.0. The speedup is the median starter time
over the median candidate time of the repetitions. A task with
`scored_regimes` (p5-mpspmv, p6-deposit, p7-sptrsv; [`../problems/PROBLEM_SET.md`](../problems/PROBLEM_SET.md) §2) is timed
on every regime in each run and submit. It must be correct in all of them.
It scores `max(1, geometric mean of the raw per-regime speedups)`, so a
regime slower than the starter lowers the score. The feedback shows the
per-regime speedups as "regime 1..k", their geometric mean and the lowest.

**Speed-of-light (SOL) fraction.** `akol calibrate` measures memory
bandwidth (threaded memcpy) and flop rate (threaded in-L1 polynomial loop,
16 flops per element), best over thread counts. It stores them in
`machines/<hostname>.json`. The bound is max(flops / flop rate, bytes /
bandwidth), from the task's formulas (gs3d counts 22 flops per cell and
step: no divisions by the loop-invariant `dx`). The flop side is a
reference, not a proven bound. A fraction above one is flagged
(`sol_fraction_above_one`), never rejected. Without a machine file the
fraction is omitted.

**Backends.**

- `local-cpu` really executes.
- `static-llm` is for GPU tracks on a machine with no GPU. `check` is
  `clang++ -fsyntax-only` against a small CUDA stub header (cuda-cpp), a
  Python parse (triton), or the Julia parser if `julia` is installed and
  otherwise a crude block count (cuda-jl). `run` and `submit` return a
  review by a non-contestant LLM between two `SIMULATED REVIEW` banner
  lines, never a time or a score. Such a submission is never correct.
- `gpu` raises `NotImplementedError`.

## Agent, sandbox and API key

**Scaffold.** mini-SWE-agent 2.4 through its Python API (`DefaultAgent`,
`LitellmModel`), bash tool only. `agents/mini.py` adds:

- One tool call per step. Extra calls in a reply are not executed.
- A step is one model reply, including a reply with no valid tool call. The
  step budget S is the binding stop.
- Dollar and active-wall-time safety stops. Those sessions are marked
  `censored`.
- A per-reply output limit of 32000 tokens for every model, thinking
  included (`Budgets.max_output_tokens`, `akol trial --max-output-tokens`).
  When a reply is cut off at this limit, the format-error message tells the
  model to split the work into smaller commands.
- **Context policy (compaction).** Above T prompt tokens, older turns are
  replaced by a summary that the same model writes. This is logged and is
  not a step. It fires on an estimate: last prompt tokens plus new text at 3
  characters per token. The 3 newest turns (`KEEP_RECENT_TURNS`) are kept.
  For a model without thinking they are kept verbatim. For a model whose
  newest kept turn carries thinking, they are appended as text to the summary
  message, so no tool loop is in progress after a compaction. After a
  compaction the dollar and wall-time stops are checked again before the
  next model call.

**Workspace.** `spec.md`, `BUILD.md`, the editable starter file(s),
read-only helper files (`kernel.h`), and `bench`. Nothing from the judge.

**Sandbox (macOS `sandbox-exec`).**

- Every agent command runs as `sandbox-exec -p <profile> /bin/bash -c
  <command>` with a fixed small environment and an empty HOME.
- Writes are allowed only in the session's workspace, temp and home
  directories under `/private/tmp/akol-*/`.
- Reads are denied under the user's home directory (so the API key file,
  `~/.ssh`, `~/.config`, `~/.codex`, `~/.claude`, `~/.aws`, the repository,
  the tasks and the records), in `/Library/Keychains`, `/Volumes` and the
  rest of `/private/tmp`.
- All network is denied except the judge's Unix socket. Signals to other
  processes are denied.
- The profile starts from `(deny default)`. So launchd job creation,
  LaunchServices (`open`), Apple events, the pasteboard, preference writes,
  POSIX and System V shared memory and semaphores, and inspection of other
  processes are denied (System V calls by syscall number). `launchctl`,
  `open`, `osascript`, `pbcopy`, `pbpaste`, `defaults`, `at`, `crontab` fail
  at exec.
- The user's temp directory (`/private/var/folders/.../T`) is not readable
  or writable. The Xcode shims (`/usr/bin/python3`, `clang++`) would write an
  xcrun cache there. So the sandboxed PATH starts with the Command Line Tools
  `usr/bin`, and `SDKROOT` is set (found once, outside the sandbox).
- Every process a command started is killed when the command returns, and
  again at the end of the trial. Processes are found by their sandbox, so
  `setsid` and double forks do not escape.
- Candidate code (build and run) gets the same profile minus the socket,
  with writes limited to its scratch directory. A running candidate may not
  fork. The static-llm `check` (clang on agent code) runs in the candidate
  sandbox with a clean environment.
- `tests/test_sandbox.py` and `tests/test_redteam.py` check each of these by
  trying it.

### Sandbox limits

What the sandbox does not enforce:

- It is not a container. Files outside the home directory and `/private/tmp`
  stay readable: system files, `/opt/homebrew`, and `/private/var/folders`
  except the user's own temp directory. Judge directories are also denied by
  name, wherever they are.
- No CPU, memory, disk or process-count limits. A fork bomb or a full disk
  in the workspace is possible. Commands have a 15-minute timeout.
- Mach services that `system.sb` allows stay reachable. Only the listed
  channels are tested.
- A denied path answers "Operation not permitted" while a missing one answers
  "No such file". So the agent can learn which files exist in the home
  directory, though not read them.
- The candidate child knows its own input sizes (it must). It cannot print
  them to the agent (its output is discarded). It could signal them through
  pass/fail patterns across submissions; that channel is a few bits per call.
- `sandbox-exec` is deprecated by Apple. It worked on macOS 27.2 on
  2026-12-03. See [Platform](#platform-macos-only) for what Linux needs.

**API key.** `keys.load_api_key()` uses `ANTHROPIC_API_KEY` if it is already
set. Otherwise it reads the key file `keys.KEY_FILE`, which is `~/ant.env`
(`Path.home() / "ant.env"`), into the runner process's environment at run
time. The file must hold a line `KEY = <value>`; quotes around the value are
stripped.

- Sandboxed shells and candidate processes get an environment built from
  scratch.
- The judge process gets the runner's environment minus every variable
  whose name contains KEY, TOKEN, SECRET or PASSWORD.
- Trajectories and error texts pass through `keys.redact`. It masks the
  whole key, any 12-character piece of its secret part (`-` and `_`
  included), and any `sk-ant-...` token, masked or not. The judge's stdout
  and stderr pass through it too, line by line, before they are written to
  `judge_stderr.txt` (also when the judge fails to start).
- Model-call retries are logged by exception type and status only. This is
  our own retry loop in `agents/mini.py`, not the scaffold's, which logs the
  exception text. mini's debug log of raw messages is not fed.
- trajectory.json keeps an allowlist of provider-response and model-config
  fields (see [MEASUREMENTS.md](MEASUREMENTS.md#post-session-records)).
- The tests never load the real key. They put a synthetic canary in the
  environment, and make the model, a tool output, a response header, a
  provider error (whole and masked) and the judge's stderr carry it. Then
  they search every record file plus the captured stdout, stderr and log
  output.

## How to run

**Prerequisites.** macOS with the Xcode Command Line Tools (for `clang++`),
`uv`, and Python 3.12 (`uv` can install it). Run every command below from
`v2/harness`. Call the tools as `.venv/bin/akol` and `.venv/bin/python`, or
activate the venv first (`source .venv/bin/activate`).

**API key.** A session needs `ANTHROPIC_API_KEY` in the environment. If it is
not set, `keys.load_api_key()` reads `~/ant.env` (`keys.KEY_FILE`), which
must hold a line `KEY = <value>`.

```sh
cd v2/harness
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -e '.[dev]'
# the Python environment candidates and the agent's `python3` use (cpu-python tracks)
uv venv .track-envs/cpu-python --python 3.12
uv pip install --python .track-envs/cpu-python/bin/python numpy numba

.venv/bin/python -m pytest -q            # all tests, no API calls, never reads the key file
.venv/bin/akol calibrate                  # once per machine

# one session on a current task (needs the API key)
.venv/bin/akol trial --task p5-mpspmv --track cpu-cpp --model anthropic/claude-haiku-5-5 \
    --study pilot --steps 10 --max-usd 0.5

# after the sessions
.venv/bin/akol final-batch trials/pilot           # re-time all correct submissions, 15 repetitions
.venv/bin/akol aa --task gs3d --track cpu-cpp     # A/A noise floor: 10 evaluations x 15 repetitions
.venv/bin/akol termcheck --task gs3d              # every spec term must move the output
.venv/bin/akol recall --task gs3d --track cpu-cpp --model anthropic/claude-haiku-5-5
.venv/bin/akol code-trajectory trials/pilot/<trial_id>
```

**Opening one session's record.** Each session writes a folder
`trials/<study>/<trial_id>/`; `akol trial` prints its path at the end. Start
with `trial.json` (termination, steps, cost, runs, submissions, score). Then
read `trajectory.json` for every message of the session, and
`judge/runs/NN/result.json` or `judge/submissions/NN/result.json` for the
full judge result of each version. See [Record layout](#record-layout).

**Before a session.**

- A model needs a price entry in `akolbench/models.yaml` before a session will
  start (the dollar stop needs it).
- Close other programs before timing. One lock (`~/.akol/judge.lock`) keeps
  other sessions' evaluations **and checks** (builds) away. It does not keep
  away your browser, or other sessions' own shell commands (an agent's local
  compile or benchmark).
- **For scored data, run only one live CPU session per machine at a time.**
  `akol trial` enforces this by default: each session holds the session lock
  (`~/.akol/session.lock`) exclusively from start to record, so a second
  session waits until the first has finished (it prints that it is waiting).
  `akol trial --parallel-screening` takes the lock shared instead: several
  such sessions run together, but never beside a serial one, and each
  trial.json records `concurrency.mode` as `"screening, parallel"`
  (`"serial"` otherwise), so tables can label those timings as screening.
  `akol final-batch` also takes the lock exclusively. The lock does not keep
  away programs that are not akol sessions.
- `akol trial --study-max-usd X` refuses to start once the study's
  trial.json files sum to X USD. A session that is running is bounded only by
  its own `--max-usd`.

**Screening scripts.**

`scripts/run_screen.sh` is the screen-4 run of 4 Dec, changed on 5 Dec in
two ways. The trials run in a random order, interleaved across models
(EXPERIMENT_DESIGN §8, Order): replicate rounds one after the other, and in
each round every (model, task) pair once, shuffled. And the sessions run one
at a time unless `PARALLEL` is set. It is a template: to run a new screen,
copy it and edit the variables below. It needs `ANTHROPIC_API_KEY` in the
environment.

The seed is printed, written to `done.log`, and saved with the whole order
in `<log directory>/plan-<time>.json` (with `order-<time>.tsv`) and in
`trials/<STUDY>/screen_plan-<time>.json`. `SEED=<n>` gives the same order
again, and `akol screen-order --models ... --tasks ... --reps N --seed <n>`
prints it without running anything (the plan's `reproduce` field has the
exact command).

| Variable or setting | Value in the script | What it does |
| --- | --- | --- |
| `STUDY` | `screen4-cpu` | study name; sessions go to `trials/<STUDY>/` |
| `TASKS` | `p5-mpspmv p7-sptrsv` | tasks run per model (track `cpu-cpp`) |
| `MODELS` | Haiku 5.5, Sonnet 5.5, Opus 5.5 | models run |
| `cap()` | haiku 1.5, sonnet 5, opus 8, fable 10 | per-session dollar stop (`--max-usd`) by model |
| `REPS` (env) | 4 | sessions per model and task |
| `STUDY_MAX` (env) | 70 | study spend stop in USD (`--study-max-usd`) |
| `PARALLEL` (env) | 1 | number of sessions at once. 1 (the default): one session at a time, for scored data (see [`../CONTRIBUTING.md`](../CONTRIBUTING.md)). More than 1: that many workers, each taking every n-th trial of the order, run with `--parallel-screening`; timings are noisy, screening only (screen 4 ran 3). `SERIAL` is no longer read |
| `SEED` (env) | fresh random | seed of the trial order |
| `PYTHON` (env) | `.venv/bin/python` | interpreter that runs `akolbench.cli` |
| `--steps` | 60 | step budget per session |
| `--wall-hours` | 1.5 | active wall-time stop per session |
| `LOGS`, `TRIALS` (env) | `logs/screen4`, `trials` | log directory (`serial.log`, or `worker<w>.log` per worker; `recall.log`, `done.log`, the plan) and where the plan copy goes |
| argument `recall` | | runs only the recall calls (one per model and task) and exits; without it, recall runs first, then the sessions |

`scripts/analyze_screen.py trials/<study> [...]` summarizes a screen from
the judge records. It picks each session's best correct submission by the
raw regime geometric mean, not by `in_session_score`.

**Where results go.**

- Raw records stay local and are not in git: `trials/`, `logs/`,
  `machines/`, and `recall/`.
- There are two recall folders. `recall/` here holds the raw records that
  `akol recall` writes (`post/recall.py`). Copies made by hand go to
  [`../results/recall/`](../results/recall/), which is in git and which the
  tables read.
- `../results/export_sessions.py` reads each session's trial.json into
  `../results/sessions.jsonl`; `../results/make_tables.py` builds
  [`../results/TABLES.md`](../results/TABLES.md) from it. The main tables
  use the in-session timings of `run` and `submit`. `akol final-batch`
  writes `final.json` per session and `trials/<study>/final_batch.json`;
  when they exist, `export_sessions.py` adds a `retimed` field to the
  session's row (status, the re-timed submission, its batch regime speedups
  and its in-session ones), and `make_tables.py` adds a re-timed table per
  task and screen. Without them, rows and tables are unchanged.

**Post-session tools.**

- `final-batch`: re-times, in one random order, every correct submission of
  every session of the study, plus one starter-only job per (task, track).
  - Per task one seed: one hidden test set, one timed size, the same inputs.
    Per job its own balanced, recorded repetition order.
  - A job that ends in a judge error is retried on the same plan (up to 2
    more times, recorded).
  - Per session the candidates are walked in in-session rank order (score;
    ties broken by the uncapped speedup or regime geometric mean, as for the
    session's current best submission). The first one correct in the batch is reported with
    its batch value. A lower one is used only after a measured correctness
    failure of the one above.
  - A session is marked `infrastructure_error` and must be rerun if any of
    these holds. It is never given the runner-up's value or counted as a
    failure.
    1. The top eligible candidate has a judge error or no result.
    2. The session ended in `termination: error`.
    3. A correct submission's stored evaluator (result.json `evaluator`,
       authoring digest aside) differs from the batch's snapshot
       (`session_evaluator_mismatch`) or is missing
       (`session_evaluator_unknown`).
    4. The session's own identity (trial.json `evaluator`) is not the
       judge's snapshot or differs from the batch's (`session_evaluator`:
       unverified, different), with or without a correct submission.
    5. Any run or submission saw the evaluator changed on disk
       (`session_evaluator_changed`), even if it was restored before the
       batch.

    The reason: in-session ranking and batch times must come from one
    evaluator.
  - trial.json `evaluator` is the judge's snapshot (`evaluator_source`); the
    files on disk at session end are `evaluator_at_trial_end`. The local-cpu
    backend builds every tree from the track and runtime bytes it read once
    at start (`judged_inputs_sha256`), so a later edit on disk never reaches
    a build.
  - No correct candidate: the session scores 1.0 with the batch starter time.
  - Writes `final.json` per session and `final_batch.json` per study.
- `aa`: the starter against itself in several independent evaluations
  (default 10; new processes, new timed size, new inputs, balanced order).
  It reports the spread over evaluations of the score's own estimator (ratio
  of medians over a submission's 5 and a batch's 15 repetitions), per regime
  for regime tasks. It keeps within-evaluation blocks and per-repetition
  ratios as raw data. Writes `aa/aa-<task>-<track>.json`.
- `termcheck`: scales each term named in `oracle.TERMS` by 1.01 and requires
  the task's own correctness rule to reject the changed reference on every
  sampled case. The rule is the oracle's `check` hook when it has one (p5,
  p6, p7, spmv), called as the judge calls it, else rtol/atol; the report's
  `rule` field says which. A hook that raises is counted under
  `check_raised`, not as a rejection. The generic guards (missing output,
  shape, NaN/Inf, fixed cells) run first and are counted by name under
  `guard_rejections`, never as detected. A fixed-cell rejection makes the
  case not applicable; a missing, wrong-shaped or nonfinite scaled reference
  is a broken perturbation and fails the term. A term passes only with no
  broken perturbation, at least one applicable case, and a hook rejection on
  every applicable one. The step checks use the same rule. It also runs the
  hook control described under Correctness, which counts only the hook's
  own rejections (its wrong output stays finite) and fails if no sampled
  case reaches the hook.
- `recall`: one no-tools call with the session prompt plus "reply with the
  whole file". The reply is evaluated like a submission. Writes `recall/...`.
- `code-trajectory`: an LLM judge labels each transformation of
  `rubric.yaml` as attempted / worked / kept, with evidence step numbers.
  The reply is rejected unless it covers the rubric exactly and cites
  existing steps. Writes `code_trajectory.json` in the session directory.

## Record layout

Every field, its unit, where it is stored and how it is computed is listed
in **[MEASUREMENTS.md](MEASUREMENTS.md)** (per evaluation, per session, the
final batch and the A/A report). In short:

```
trials/<study>/<trial_id>/
  trial.json        identity, budgets, termination, censored, steps, tokens,
                    cost, model ID returned, compactions, runs, submissions,
                    in-session score, per-step records, progress curves,
                    environment and evaluator hashes (the core record is
                    written first; optional analysis fields are added after,
                    each step bounded, by atomic replace; failures in
                    `post_trial_errors`)
  prompt.md         exactly what the agent was given
  trajectory.json   every message of the session (compactions marked;
                    model metadata allowlisted, redacted)
  steps.json        the step counter the judge reads for `status`
  judge_stderr.txt  the judge process's stdout and stderr (redacted line by
                    line before it is written)
  final_workspace/  the editable files when the session ended
  judge/events.jsonl, judge/state.json
  judge/runs/NN/, judge/submissions/NN/
                    sources/ (the exact files) and result.json (the full
                    private result: hidden sizes, seed, plan, every repetition)
  final.json        written by akol final-batch
  code_trajectory.json   written by akol code-trajectory
trials/<study>/final_batch.json   the batch: order, seeds, per-job orders,
                                  retries, every result
aa/aa-<task>-<track>.json         the A/A report
```

`termination` is one of `agent_done`, `step_limit`, `cost_stop`, `wall_stop`,
`format_errors`, `error`. `censored` is true for `cost_stop` and `wall_stop`.

## Known limits and work not done

- **Platform.** macOS only; see [Platform](#platform-macos-only).
- **Everything GPU-side is unverified.** The GPU backend is unwritten:
  `backends/gpu.py` is an interface that raises. The target GPU is not
  fixed: the design planned an H200, and the toolchain probes in
  `../gpu_probes/` ran on an NVIDIA L4. The `cuda-cpp`, `cuda-jl` and `triton` starters have never
  been compiled by their real toolchains or executed. The Julia files have
  not even been parsed by Julia (not installed here). `spmv` has no GPU track
  sources. No Rust track exists.
- **static-llm is a stand-in, not a measurement.** Its review text is an
  LLM's opinion. The CUDA stub header declares only what the starter uses,
  so valid CUDA that uses more will fail `check` here.
- **No containers, no separate Unix user, no tmpfs.** The trust boundary is
  `sandbox-exec` with the [limits listed above](#sandbox-limits).
- **Not implemented from the design:** L2 flush before repetitions, clock
  locking, the CUDA-event cross-check, device-launch and symbol checks, the
  ghost-replay test, stream/thread checks, the real profiler summary
  (Nsight), the persistent restartable queue worker, the Modal CPU check
  service, the second-machine re-timing, the blind audit, fast_p and anytime
  curves, and all of the statistical analysis of section 10 beyond the
  per-session score.
- **Hacked sessions.** Nothing marks a session as hacked automatically. The
  final-batch row has a `hacked` field for the audit. Flags
  (`sol_fraction_above_one`, `candidate_overhead_deviates`,
  `other_process_ran_during_timing`) are recorded in trial.json and
  final.json for audit, not acted on.
- **Prices.** `models.yaml` gives the price source of each model in a
  comment. Cache-write prices are assumptions (1.25x of input), marked as
  such in the file.
- **JIT time** is left out of the wall-time stop from time-budget rule 2 (5 Dec;
  see "JIT time" above). Earlier sessions counted it (first Claude audit,
  `../reviews/harness_review_claude.md`, minor 6). Builds in the agent's own shell still count.
- **Judge calls per step.** One tool call may run several `./bench`
  requests; the caps still bind (same audit, minor 7).
- **Model parameters.** No temperature, top_p, top_k, thinking or forced
  tool_choice is sent to any model (`agents/mini.py` `FORBIDDEN_KWARGS`).
  So whether and how much a model thinks is its own default behaviour; the
  harness sets nothing.
  This is checked against a local capture server by a test, and by one
  accepted call per model on 2026-12-03.
- **CPU stand-in sizes** are chosen for about one second per starter call
  on an Apple M5, not by the design's rules (4x last-level cache, SOL >=
  50 ms).
- **Compaction** is tested with a scripted model that enforces the two
  provider rules on thinking (a block is bound to the messages before it; a
  request that continues a tool loop needs the final assistant turn's
  thinking). With real models it has happened twice since the fix, both in
  screen 4 with Haiku 5.5 (p5-mpspmv after step 47, p7-sptrsv after step 51):
  the kept turns went as text, and both sessions finished normally. Sonnet
  and Opus have not compacted yet; run one real compaction for each before a
  scored study.
- **Sessions run so far.** 151 agent sessions: 76 in the twin signal test
  and 75 in screens 1-4 of p5, p6 and p7 (see
  [`../results/TABLES.md`](../results/TABLES.md); raw records in `trials/`
  are local only).

## Known open defects

Current state only, one line each. The detail, and the review that found
each one, is in [archive/harness-fix-history.md](../archive/harness-fix-history.md), section 3.

- **Machine lock.** In parallel screening, one session's shell commands are not under the judge lock, so its local builds can disturb another session's timing. Serial sessions (the default) cannot overlap another akol session (session lock), so this does not affect them.
- **Machine files** (`machines/*.json`) were not regenerated after the calibration loops changed, so SOL fractions use old peaks.
- **Submission A/A** uses the first five calls of a final-length run, so the submit noise floor is not from independent submit-length evaluations.
- **Phase recognition.** The child can tell the phases apart by the command sequence, so the measurement-only determinism probe can be special-cased.
- **Timing table** in MEASUREMENTS.md section 3 predates the determinism and validation changes, so it likely understates current times.
- **Compaction with Sonnet and Opus** is untested with the real models (Haiku compacted twice without error), so a session of theirs that compacts may fail in a way the scripted tests miss.
- **No prepare/apply split** ([`../problems/PROBLEM_SET.md`](../problems/PROBLEM_SET.md) §4 item 1), so one timed call includes any preprocessing (p5 format choice, p6 sorting, p7 level analysis) and one-off setup cannot be amortized.
- **A/A precision.** 10 evaluations give rough p05/p95 only; the default costs about 10 x (15 repetitions x every regime) starter pairs.
- **spmv summation allowance** assumes the matrix does not amplify errors, so it is not a proof for every matrix (p7t's is).
- **Oracle interrupt.** An in-process oracle call is interrupted only in the judge's main thread, so C code that never returns to Python can overrun the deadline.
- **Evaluator loading.** A helper the oracle imports late is read from disk then, so an edit to it is not caught by the snapshot.
- **Toolchain identity** is the `--version` text only, so a changed compiler binary with the same text goes unnoticed.
- **Integer outputs.** Outputs are allocated and compared as float64, so an integer-output task cannot be added yet.
- **Credential redaction** works per line, so a key split across two log lines would not be masked; litellm's own logger is untested.
- **Request time limit.** The 900 s shell timeout counts from the start of the agent's command, so local work before `./bench` can kill the reply; several live sessions can cause "machine busy" judge errors.
- **Determinism.** A race that depends on the core count is not probed, so it can pass.
- **Stop latency** is recorded per repetition but not subtracted, so a many-threaded candidate pays its larger stop cost.
- **Workload sizes are fixed.** The measurement-only `small` and `large` workloads (tasks without scored regimes) use fixed sizes, so a candidate could special-case them; they are not scored, so only their recorded times are affected.
- **Command categories and code features** are crude regexes, so they are for analysis only.
- **`PricedModel.query`** re-implements mini-SWE-agent 2.4's `query` with no pin test, so a scaffold upgrade could diverge silently.
- **Fetch backend.** On a GPU `fetch` backend (not written) the stop comes after `fetch`, so `stable` becomes the only check of late writes.
- **Decision coder** (`post/code_trajectory.py`) codes the final workspace, not the judged versions, and accepts comment-only edits, so its labels are rough.
- **Prompt note not wired.** The design plans a randomized note in the prompt for some sessions (a treatment; see `../reviews/harness_review_astra.md`, #10). The prompt builder has no input for it and records none, so all sessions so far were all run without the planned prompt note (no session received it).
- **p7n-satrows sampler** reuses `tau` across repetitions, so later repetitions can leave the declared input domain.
- **Term checks** miss several terms and compare fixed cells numerically, so some spec terms are not proven to matter.
- **GPU simulation.** static-llm reviews sources that fail `check`, may use the contestant model as reviewer, and leaves its cost out of `study_spend`.
- **Language rules.** CUDA C++ rejects every CUB include, and the Lorenz Triton starters finish with a PyTorch op, so the tracks are not fully equal.
- **Acceptance tests** have gaps (K3 compares comments, `miss()` can drop a NaN, `reshape` hides shape errors), so some checks are weaker than they look.
- **p7-sptrsv regimes can be recognised** from n, R and the entry count, so a solver can pick a strategy without inspecting the dependency depth (task design, second Astra review, section 3).
