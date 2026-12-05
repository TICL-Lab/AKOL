# Language probe: one-shot GPU kernels in CUDA C++, Triton and CUDA.jl (AKOL v2, P6 + P7)

A small, self-contained side study for AKOL v2. Models get one task text and
one starter file, and write a faster GPU kernel in one language, once, with
no feedback (one-shot). Every kernel runs in one batched job on one NVIDIA T4
(sm_75, 16 GB, CUDA 12.6), on two AKOL tasks:

- **P6** charge deposition (cloud-in-cell on a periodic 3D mesh; scatter with
  float64 atomics or a sort/binning scheme), 5 regimes: clouds, uniform,
  dense, sorted, sparse.
- **P7** chained sparse lower-triangular solves (R forward substitutions per
  call, each right-hand side depends on the previous solution), 5 regimes:
  wide (R 32), hubs (R 32), mesh (R 32), chain (R 8), wide_r1 (R 1).

Planned load: 2 models x 2 tasks x 3 languages x 5 reps = 60 kernels, plus
the 6 starters.

## Rerun changes (after job langprobe-gpu-12051439, 5 Dec)

- P6 Julia "child exited -9 before the first kernel" was the runner's own
  budget kill, not an out-of-memory kill: the fair-share deadline of that group
  (~150 s) ran out while CUDA.jl was still loading and compiling the starter.
  The budget now never stops a child before its starter has finished (start-up
  is bounded by `--startup-timeout`, x1.5 for Julia). Shares are weighted by
  expected cost (Julia kernels 2.5x, plus CUDA.jl start-up). Children print
  host MemAvailable at start and after loading, the Julia child frees host
  copies after each case, and groups still run one after another (two children
  never coexist).
- The P7 Triton starter crashed Triton 3.8's TritonGPURemoveLayoutConversions
  on sm_75. It now uses the same algorithm with a spin loop that carries only a
  scalar, and masks instead of `if` blocks, plus a documented fallback (the
  same sync-free algorithm, one lane per row). This is not compile-checked
  locally (no Triton on macOS).
- P7 sizes were rescaled from the measured starter times (see
  `tasks/p7/task.py`). Hubs and mesh now run R = 8, because at R = 32 the
  sync-free starter cannot get under ~25 ms on hubs at any n.
- `--groups` (job.sh: `LP_GROUPS`) runs a subset; `submit.sh` leaves other
  groups' kernels and `*.raw.txt` out of the payload. Kernel timeouts are now
  90 s for CUDA/Triton and 150 s for Julia.
- `prompts/` are kept exactly as they were sent to the models. They contain
  the first P7 Triton starter, and P7's "most timed calls use a chain of a few
  tens of solves" now holds for one regime only (wide, R = 32).

## What it measures

- **Correctness** of each kernel with the task's own judge rule (vendored
  oracles, `tasks/*/oracle.py`, verbatim copies of
  `akol-pub/v2/harness/tasks/{p6-deposit,p7-sptrsv}/oracle.py` at commit
  0670b8b): the five timed regimes, the task's hidden small cases (P6: both
  value families; P7: all four graph families and both right-hand sides),
  and two large cases (P6: exact family, bit for bit, the second called
  twice; P7: "mixed" block-diagonal matrices). The output of the last timed
  repetition of each regime is checked too. Outputs are filled with NaN
  before every call.
- **Speed relative to the same language's starter**: per regime, 3 warmup
  calls of each, then 10 repetitions of (candidate, starter) in alternating
  order (ABBA), in the same process. Reported: ratio of median wall times
  (`speedup_vs_lang_starter`) and the median of the paired ratios. Wall
  time = device sync, `perf_counter`/`time_ns`, call, device sync (the whole
  call, launch overhead included). CUDA-event times are recorded beside it.
  Score per kernel as in AKOL: geometric mean over the 5 regimes, minimum
  beside it, only if every case is correct.
- **Absolute speed across languages**: `speedup_vs_cuda_starter` = the CUDA
  C++ starter's median time on that regime (from its own run) / the
  candidate's median time. Measured in different processes, so it carries
  more noise than the in-process ratio. The starters' own rows are A/A runs
  (starter against itself) and show the timing noise.

## What it does not measure

- Not an agent trial: one shot, no compiler or judge feedback, no second
  attempt. A kernel that does not compile or is wrong scores nothing; the
  probe reports why (compile log tail, error text, failing check).
- One GPU (T4, Turing, low float64 rate), two tasks, 5 reps per cell. The
  study's device is the H200; results on a T4 say little about absolute
  Hopper performance. Language effects on hardware paths (instruction
  selection, launch costs) can differ there.
- No sanitizer runs (racecheck/memcheck), no determinism checks beyond the
  P6 exact-family repeat, no checks of the "no caching across calls" rule
  beyond fresh inputs per case. A kernel that caches results keyed on
  pointers would not be caught across regimes with different buffers, but
  is not prevented either.
- P7 GPU sizes are smaller than the CPU track's (see "Sizes").

## Starters

Same algorithm in all three languages (`starters/`):

- **P6**: one kernel zeroes the mesh, then one thread (Triton: one lane) per
  particle does eight float64 atomic adds. 32-bit index math everywhere.
- **P7**: "sync-free" forward substitution, one launch per step: one warp
  (Triton: one program of one warp, 32 lanes) per row in index order; each
  lane takes every 32nd off-diagonal entry, spins on a per-row flag until the
  row it reads is final for this step (polled with an atomic add of 0), then
  fences and accumulates; the warp sums the lanes and one lane writes `x[i]`,
  fences and sets the row's flag to `k + 1`. Flags are zeroed once per call
  (library fill) and kept between calls. Why not a serial starter: one GPU
  thread doing forward substitution would take seconds per call at any useful
  size. Two caveats: (1) like every sync-free solver it assumes thread blocks
  (Triton programs) start in index order, which NVIDIA hardware does in
  practice but CUDA does not promise; (2) its memory-ordering pattern
  (fence + relaxed atomics in CUDA C++ and CUDA.jl, acquire/release atomics
  plus a CTA barrier in Triton) has not yet run on a GPU (see "Not verified").

## Sizes (why)

- **P6**: P6's own timed sizes (task.yaml `timed_range`, `workload_range`):
  mesh 137..151 per side (21-27 MB of float64, larger than the T4's 4 MB L2),
  3.0-3.3M particles; sparse 150..170 per side, 28-37k particles. Drawn once
  from a fixed seed. Estimated starter time on a T4: a few ms per call for
  the four dense regimes (25M float64 atomics into a mesh 6x the L2), ~0.2 ms
  for sparse (zeroing dominates, by design).
- **P7**: P7's R per regime, smaller n. The critical path is about R x depth
  dependent row steps, ~1-3 us each for the starter, so the CPU sizes would
  take seconds on chain and hubs. Chosen n: wide ~131k (depth 6-14), hubs
  ~32k (80-140 hubs per solve in sequence), mesh ~65k (depth ~300), chain
  ~5k (depth ~n/8), wide_r1 ~529k (P7's own size, one solve). Estimated
  starter time: ~1-40 ms per call. These are estimates from latency
  arithmetic, not measurements.

## Files

| Path | What |
|---|---|
| `tasks/p6/`, `tasks/p7/` | `task.py` (case list, GPU sizes, build, check), `oracle.py` (vendored judge oracle), `task_text.md` (task text source), `spec_gpu.md` (generated: task + the three interface sections) |
| `prompts/<task>_<lang>.md` | generated one-shot generation prompts: task text, device/checking/timing rules, one interface section, the starter, "answer with exactly one fenced code block" |
| `starters/<task>_<lang>.{cu,py,jl}` | the baselines |
| `kernels/<task>/<model>_<lang>_<rep>.{cu,py,jl}` | model kernels (lang from the extension: `.cu` CUDA C++, `.py` Triton, `.jl` CUDA.jl) |
| `runner.py` | `prepare` (cases + references), `compile` (no-GPU build/load check), `run` |
| `child_py.py`, `child.jl` | one process per (task, language) runs all kernels of that language with inputs uploaded once; resume after crash |
| `dry/` | CPU stand-ins (numpy, plain Julia) including deliberate wrong / crash / hang / error kernels, for testing the runner without a GPU |
| `build_prompts.py` | regenerates `spec_gpu.md` and `prompts/`; `extract` copies the fenced block of a model response into `kernels/` |
| `job.sh` | `cpu` (dry run) or `gpu` (the run): installs, prepare, run, results to the log |
| `submit.sh` | builds the payload and prints the `lightning run job` command; does not run it |
| `unpack_log.py` | recovers `results.jsonl` and the results tarball from a job log |

## How to run

1. Generate kernels (not done here): send `prompts/<task>_<lang>.md` to each
   model, save each response, then
   `python build_prompts.py extract response.txt kernels/p6/<model>_cuda_<rep>.cu`
   (model names without underscores).
2. Optional local check: `python runner.py prepare --small --work /tmp/w && python runner.py run --dry --work /tmp/w`
   (numpy stand-ins; add `--langs numpy,julia` with `JULIA=...` for the
   plain-Julia path of `child.jl`).
3. Optional CPU dry run on Lightning (installs timed, every file compiled /
   included, Triton starters in the Triton interpreter):
   `bash submit.sh cpu && bash submit_cmd_cpu.sh`.
4. GPU run: `bash submit.sh gpu && bash submit_cmd_gpu.sh`. A first run with
   no files in `kernels/` (starters only, ~8-10 min) checks the starters on
   the T4 and measures their times before the full run.
5. Results: the job log holds `results.jsonl` between
   `=== RESULTS_JSONL_BEGIN ===` / `END` markers, the summary tables, and a
   base64 `results.tar.xz` (results, timing lists, child logs) between
   `RESULTS_TAR_XZ_BASE64_BEGIN` / `END`. Fetch and unpack:
   `lightning job logs <name> > log.txt && python unpack_log.py log.txt out/`.

Crash isolation: the parent watches a progress file. If a child dies inside
a kernel (segfault, sticky CUDA error such as an illegal address), that
kernel is recorded as `crash` and a new child continues with the rest. A
kernel that exceeds 60 s (Julia: 120 s, JIT included) over all its cases is
killed and recorded as `timeout`. If the starter itself fails, the rest of
that (task, language) group is `base_failed`. `--budget-s` stops starting
kernels before the job's wall budget runs out: each (task, language) group
gets a fair share of the remaining time (unused time passes on), and within
a group kernels run rep-major (rep 1 of every model, then rep 2, ...), so a
short budget drops the highest reps of all models evenly (`skipped_budget`).

## results.jsonl

One line per (kernel, case): `task, kernel, model, lang, rep, case, timed,
sizes, status` (`ok`, `compile_error`, `error`, `crash`, `timeout`,
`skipped_budget`, `base_failed`, ...), `correct`, `checks` (per call: ok,
worst_ratio, details), and for timed cases `cand_wall_ms`, `base_wall_ms`
(medians), `cand_event_ms`, `base_event_ms`, `speedup_vs_lang_starter`,
`paired_ratio_median`, `cuda_starter_ms`, `speedup_vs_cuda_starter`, and the
raw lists `cand_wall_ms_all`, `base_wall_ms_all`.

## GPU time (estimate)

Installs ~5-6 min (apt, torch ~75 s, Julia + CUDA.jl ~3-4 min in parallel;
from the 4 Dec L4 jobs), case preparation in parallel (~7 s per large P6
case on an Apple M5, 2 workers). Run: ~2-5 s per CUDA/Triton kernel, ~5-15 s
per Julia kernel (JIT), plus ~30-60 s CUDA.jl start per task: ~8 min for 66
kernels if most behave; slow or hanging kernels are bounded by the timeouts
and the budget. Total ~15-19 min on the T4; `LP_TOTAL_S` (default 1140 s)
caps the run.

## Not verified locally (no GPU, no nvcc/Triton on the Mac)

- The GPU starters have not run on a GPU. CUDA C++ starters passed only a
  host-compiler syntax check with stub CUDA headers. The CPU job compiles the
  `.cu` files, imports the Triton files, includes the Julia files and runs
  the Triton starters in the Triton interpreter (hidden cases); CUDA C++ and
  CUDA.jl kernel code is first executed on the GPU run.
- CUDA.jl starters: checked on the Mac with CUDA.jl 6.5.1 (on Julia 1.11.7,
  not 1.13.4) without a GPU: every API name exists, the files include into
  modules, and all three kernels compile to LLVM IR for sm_75 with no
  invalid calls besides CUDA.jl's own exception runtime (float64
  `atomicrmw fadd` in P6; in P7 the flag poll is `atomicrmw or 0`, the
  publish a device fence plus a relaxed atomic store). PTX and SASS were not
  generated (no NVPTX back-end / ptxas on macOS).
- PyTorch 2.14.1 cu126 and Triton 3.8.0 on sm_75 (both ran on sm_89 on 4 Dec).
- Starter times on the T4 (the size choices rest on estimates).
- Payload size limits of `lightning run job --command` (submit.sh splits
  payloads over 100,000 base64 characters into environment variables).
