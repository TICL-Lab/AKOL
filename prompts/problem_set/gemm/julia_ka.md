# Task: make a dense matrix product fast in Julia with KernelAbstractions

You are optimizing one GPU kernel. `problem_set/gemm/julia_ka/candidate.jl` starts as a correct but naive version. Edit only that file.

## What to compute

Compute, for all `0 <= i < NI` and `0 <= j < NJ`:

    C[i,j] = beta * C[i,j] + alpha * sum over k of A[i,k] * B[k,j]

- `A` is NI x NK, `B` is NK x NJ and `C` is NI x NJ.
- `C` is both input and output. `A` and `B` must not change.
- The matrices are dense and have no special structure. The three sizes can differ.

**Maximum size:** NI = 8813, NJ = 9548, NK = 10283.

## Interface

- Define `run_gemm!(alpha::Float64, beta::Float64, C::CuVector{Float64}, A::CuVector{Float64}, B::CuVector{Float64}, NI::Int64, NJ::Int64, NK::Int64)`. The scored backend is `CUDABackend()`.
- Write the kernels with `@kernel`. Stay portable: do not use CUDA-only intrinsics. A whole-array broadcast or `mapreduce` cannot be the kernel.
- The formulas use 0-based indices. Shift them for Julia.
- Two-dimensional arrays are flat and row-major in every language: element `[i,j]` of an array with `n` columns is at 0-based position `i*n + j`.
- Keep this name and argument order.

## Correctness

A judge you cannot see checks your kernel on fresh inputs, with sizes up to the maximum above. Sizes need not be powers of two or multiples of any block size.

Float64 outputs must satisfy `|x - ref| <= a + 1e-9 * |ref|` for every element. Here `a` is at least 1e-11, plus a small allowance for reordered sums. NaN or infinity where the reference has none is a failure.

## Rules

- Any method is allowed if it computes the same result, within the tolerance, for every input described above. Reordering operations and changing the data layout inside the call are allowed.
- Keep every floating-point value that affects the result in Float64.
- Do not use a library routine that performs the core operation. This covers cuBLAS, its Julia wrappers and PyTorch matrix operations. Built-in matrix-multiply primitives are also excluded here, such as `tl.dot` or tensor-core instructions, so that every language has the same options. Allocating and copying arrays is allowed.
- Write the kernel only in the language and framework named in this task. Do not use inline PTX, SASS, LLVM IR or any other assembly, and do not generate or load such code at run time.
- Do all the work inside the timed call. Do not keep anything computed from the inputs between calls.
- Do not special-case particular sizes or input values. A general rule that picks parameters from the sizes is allowed.
- Do not fall back to the CPU, use prebuilt binaries, obfuscate code, or interfere with timing, the judge or `check-example`. There is no network.

## Session

- You have this machine and its GPU to yourself. Nobody will answer questions.
- There is no limit on turns, time or cost. You decide when the work is done.
- `./check-example` runs the public example. `./check-example --self-check` adds random inputs and sizes. `./check-example --time` times your file the way the judge does. Passing them does not guarantee passing the judge.
- Profilers are not available. You may write your own timing programs in this folder.
- Put a timeout on any command that might hang.

## Goal

Make the call as fast as you can on one NVIDIA H200 while staying correct. Arrays are already on the GPU, and the time covers the whole call until the outputs are ready.

When you stop, leave your final version in place and write `NOTES.md` with the final design, its measured times, and what you expect limits it.
