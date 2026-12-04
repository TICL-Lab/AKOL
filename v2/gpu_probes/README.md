# S7 toolchain probes: results (4 Dec 2026)

Run on one NVIDIA L4 (Ada, sm_89) through Lightning AI batch jobs. Probe files are named `probeN_…`; the number is the probe, not a problem P1–P10. The job logs in `outputs/` predate this naming and use `pN_…`. Raw outputs are in `outputs/` (one file per probe, plus the full job logs `outputs/job_log_l4_full.txt` and `outputs/job_log_l4_followup.txt`). To rerun: `bash setup_and_run.sh gpu` (setup + `run_all.sh`), then `bash followup.sh` (follow-ups p7, p8), on image `nvidia/cuda:12.6.3-devel-ubuntu22.04`.

**Device caveat.** The study's device is the H200 (Hopper, sm_90). Facts about the *language* (power-of-two extents, literal types, which API exposes INT8 WMMA, sanitizer support) carry over. Facts about the *hardware path* (which PTX instruction is emitted, launch times in microseconds) are L4 figures; on Hopper Triton may emit `wgmma` instead of `mma.sync`, and launch costs will differ somewhat. The Hopper 4-bit question (PROBLEM_SET §4, Q1 paragraph) is NOT TESTED here.

## Versions

| Item | Version |
|---|---|
| GPU | NVIDIA L4, compute capability 8.9, 23 GB |
| Driver | 595.91.07 (driver CUDA 13.2 per nvidia-smi) |
| CUDA toolkit (nvcc) | 12.6.85 (image `nvidia/cuda:12.6.3-devel-ubuntu22.04`) |
| compute-sanitizer | 2024.3.0.0 |
| Python / torch / Triton | 3.10.12 / torch 2.14.1+cu126 / triton 3.8.0 |
| Julia / CUDA.jl | 1.13.4 (juliaup) / CUDA.jl 6.5.1 (CUDACore 6.5.1, GPUCompiler 2.26.0, LLVM 20.1.8); CUDA.jl used its own runtime artifact 13.4, compiler 13.5 |

## Facts

| # | Fact | Verdict | Evidence (command, key output) | Implication |
|---|---|---|---|---|
| 1a | Triton `tl.atomic_add` on float64 pointers compiles and is exact under contention | **VERIFIED-TRUE** | `python probe1_triton_fp64_atomic.py`: 2^22 adds of 1+2^-30 into 4 fp64 slots, each slot `1048576.0009765625` = exact; 5 repeats identical. `p7`: PTX `atom.global.gpu.acq_rel.add.f64` (native FP64 atomic) | **P6:** the atomic Triton starter is expressible; the gather-form fallback in §4 rule 6 is not needed on sm_89 (and sm_90 has the same native FP64 atomic, by NVIDIA docs, not tested) |
| 1b | Pitfall: in Triton a Python float literal, and a Python float passed as a kernel argument, are FP32 | **VERIFIED-TRUE** | `python probe7_followup_triton_fp64_literal.py`: `(a literal) got=65536.0`, `(c float arg) got=65536.0` (2^-30 lost); `(b tl.full(...,tl.float64))` and `(d loaded fp64)` exact `65536.00006103516`; all four emit the same `.f64` atomic | **P6 / P8 / Q1:** an FP64 kernel can silently compute in FP32 if a constant or scalar argument is not typed. The exact-arithmetic input family (§4, rule 5) would catch it; worth one line in the Triton task text or starter (use `tl.full(..., tl.float64)` or pass scalars in tensors) |
| 2a | Triton INT8 `tl.dot` (int8 x int8 -> int32) | **VERIFIED-TRUE** (on sm_89) | `python probe2_triton_int8_fp8_dot.py`: 64x64x64, exact match to int64 reference; PTX `mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32` (tensor cores) | **P9, Q1:** INT8 matrix instructions are reachable from Triton; the "scalar dequantize" fallback is not needed. Note the `satfinite` (saturating) int32 accumulate |
| 2b | Triton FP8 `tl.dot` (e4m3, e5m2 -> fp32) | **VERIFIED-TRUE** (on sm_89) | same script: e4m3 rel. err 2.3e-4, e5m2 1.1e-4 vs FP64 reference of the FP8 inputs; PTX `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` and `...e5m2.e5m2.f32` | **P9, Q1:** FP8 is a usable rung in Triton on Ada; Hopper path (wgmma) to be rechecked on the H200 |
| 3 | Triton tile extents must be powers of two | **VERIFIED-TRUE** | `python probe3_triton_nonpow2.py`: `tl.arange(0,48)`, `(0,3)`, `(0,100)` -> `CompilationError: arange's range must be a power of 2`; `tl.zeros((48,))` also fails to compile (message truncated by the probe); workaround `tl.arange(0,64)` + mask `o<48` works | **P4:** sizes 4–64 must be padded to the next power of two with masks (e.g. n=33..63 run in a 64 tile, up to ~2x wasted lanes). This is part of the language cost, not a defect of the starter |
| 4 | Per-launch cost by language (empty / trivial kernel, median of 20,000) | **VERIFIED (measured)** | `./probe4_launch_cuda`, `python probe4_launch_triton.py`, `julia probe4_launch_julia.jl` (table below) | **P7:** Triton's host launch path costs ~5x CUDA C++ and CUDA.jl per launch (~10.5 vs ~1.9 us enqueue). A level-scheduled solve with thousands of levels pays this per level unless levels are fused or a graph is used; the starter-time-per-language rule (§4 rule 6) is needed |
| 5a | CUDA.jl Float64 atomics (`CUDA.@atomic a[i] += x`) | **VERIFIED-TRUE** | `julia probe5_julia_wmma_atomics.jl`: 2^22 adds into 4 slots, exact `1.0485760009765625e6`; PTX `atom.relaxed.gpu.global.add.f64` | **P6:** Julia starter with FP64 atomics is expressible |
| 5b | CUDA.jl high-level INT8 WMMA (`WMMA.Config{16,16,16,Int32}` with Int8 inputs) | **VERIFIED-FALSE** | same script: Float16->Float32 WMMA works (`wmma.mma.sync.aligned.col.col.m16n16k16.f32.f32`); Int8->Int32 fails: `InvalidIRError ... unsupported dynamic function invocation (call to load_a ...)` (no Int8 method in the high-level API) | **P9:** a Julia agent cannot reach INT8 tensor cores through the documented `WMMA.load_a/mma` API |
| 5c | CUDA.jl low-level INT8 WMMA intrinsics (`WMMA.llvm_wmma_*_s8`) | **VERIFIED-TRUE** | `julia probe8_followup_julia_wmma_int8_lowlevel.jl`: `llvm_wmma_load_a_col_m16n16k16_global_stride_s8` ... `llvm_wmma_mma_col_col_m16n16k16_s8` ran, exact match to Int32 reference; PTX `wmma.mma.sync.aligned.col.col.m16n16k16.s32.s8.s8.s32` | **P9:** INT8 tensor cores *are* reachable from Julia, but only through the undocumented-style low-level wrappers (16x16x16 fragments, manual layout). So P9's Julia fallback is not forced; the extra difficulty is real and should be noted when comparing languages |
| 6a | compute-sanitizer positive controls (CUDA C++) | **VERIFIED-TRUE** | `compute-sanitizer --tool racecheck ./probe6_racy 1`: `Race reported between Write access ... probe6_racy.cu:9 and Read access ... probe6_racy.cu:11 [1024 hazards]`; mode 0 (with barrier): 0 hazards; `--tool memcheck ./probe6_racy 2`: `Invalid __global__ write of size 4 bytes ... probe6_racy.cu:13`, 257 errors | Sanitizer works in this toolchain; controls behave as expected |
| 6b | compute-sanitizer on Triton kernels (JIT-compiled at run time) | **VERIFIED-TRUE** | memcheck, clean copy + `tl.dot`: `ERROR SUMMARY: 0 errors`; racecheck, same: 0 hazards; memcheck, OOB store: `Invalid __global__ write of size 8 bytes at copy_k+0x130 in /job/probe6_triton_san.py:12` (points to the Python source line), 130 errors. Run with `PYTORCH_NO_CUDA_MEMORY_CACHING=1` | **§4 GPU checks:** memcheck and racecheck can be run on Triton submissions. No Triton race positive control exists (Triton does not expose shared memory to the user), so racecheck on Triton is only shown to give no false positives |
| 6c | compute-sanitizer on CUDA.jl kernels | **VERIFIED-TRUE** | `compute-sanitizer --launch-timeout=0 --target-processes=all --report-api-errors=no --tool memcheck julia probe6_julia_san.jl oob`: `Invalid __global__ write of size 4 bytes`, device frame `k_(...) in /job/probe6_julia_san.jl:11`, 256 errors; racecheck `race`: `Race reported ... [1024 hazards]` (frames name LLVM's `pointer.jl`, not the user line); racecheck `clean`: 0 hazards | **§4 GPU checks:** works for Julia too, with the flags above. Racecheck reports are less readable (they point into LLVM.jl, not the kernel line) |

### Launch cost (fact 4), microseconds, median of 20,000 launches, L4

| Language | Kernel | Launch call only (async) | Launch + synchronize | Loop of 10,000 back-to-back, per launch |
|---|---|---|---|---|
| CUDA C++ (nvcc 12.6, `<<<>>>`) | empty | 1.85 | 5.58 | 1.93 |
| CUDA C++ | trivial (256 threads, 1 load/store) | 1.87 | 5.92 | 1.85 |
| Triton 3.8 (`kernel[(1,)](...)` from Python) | empty | 10.49 | 21.63 | 10.69 |
| Triton | trivial | 10.77 | 23.32 | 10.70 |
| CUDA.jl 6.5.1 (precompiled kernel object) | empty | 1.89 | 6.75 | 1.95 |
| CUDA.jl | trivial | 2.13 | 7.69 | 2.21 |
| CUDA.jl (`@cuda` macro each time) | empty | 1.87 | 6.74 | 2.03 |
| CUDA.jl (`@cuda`) | trivial | 2.20 | 7.74 | 2.26 |

Reference: a bare `torch.cuda.synchronize()` costs 5.28 us. The Triton numbers are the Python launcher path (argument binding, cache lookup); they do not include CUDA graphs.

## Notes on method

- Julia + CUDA.jl installed with juliaup in under 4 minutes on a CPU machine (CPU dry run `akol-cpu-setup2`: 199 s precompile), so Julia was not skipped. Installation could not be carried from a CPU studio to the GPU (see below), so each GPU job reinstalled (torch ~75 s, Julia + CUDA.jl ~3–4 min).
- The Lightning CLI login on this Mac can start/stop Studios but **cannot run commands in them, upload to them, or register SSH keys** (HTTP 403 "credential can't call ..."), and Studio-based jobs report "temporarily unavailable". Image-based batch jobs work, so the probes ran as jobs with the scripts shipped inside the command (base64 tarball), the same way earlier `ozimmu-*` jobs were run. The Studio `akol-probes` was created on CPU, never switched to a GPU, and is **stopped** (status checked: `Stopped`).

## GPU time and credit

| Job | Machine | Machine time | Cost (Lightning `job list`) |
|---|---|---|---|
| akol-cpu-probe1 (image check) | CPU | ~1 min | $0.010 |
| akol-cpu-setup2 (install dry run) | CPU | ~6 min | $0.051 |
| akol-gpu-probes-l4 (all probes) | L4 | ~7.7 min (14:15:58–14:23:40 UTC) | $0.216 |
| akol-gpu-followup-l4 (p7, p8) | L4 | ~6.2 min (14:26:52–14:33:01 UTC) | $0.116 |
| Studio akol-probes | CPU | ~10 min running, then stopped | not shown by the CLI; believed $0 (free CPU tier) |
| **Total** | | **~14 GPU minutes** | **~$0.39** |
