# Task: make a two-dimensional 5-point stencil fast in Julia with KernelAbstractions

You are optimizing one GPU kernel. `problem_set/jacobi_2d/julia_ka/candidate.jl` starts as a correct but naive version. Edit only that file.

## What to compute

Repeat TSTEPS times, for all interior cells `1 <= i, j <= N-2`:

    B[i,j] = 0.2 * (A[i,j] + A[i,j-1] + A[i,j+1] + A[i+1,j] + A[i-1,j])      for every interior cell, then
    A[i,j] = 0.2 * (B[i,j] + B[i,j-1] + B[i,j+1] + B[i+1,j] + B[i-1,j])      for every interior cell

- `A` and `B` are N x N, and are equal when the call starts.
- Boundary cells of both arrays never change and must stay bit-identical.
- Both arrays are outputs. On return, `A` and `B` hold what the loop above leaves in them.

**Maximum size:** N = 11546, TSTEPS = 88. Both vary between calls.

## Interface

- Define `run_jacobi_2d!(A::CuVector{Float64}, B::CuVector{Float64}, N::Int64, TSTEPS::Int64)`. The scored backend is `CUDABackend()`.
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
- Do not use a library routine that performs the core operation. This covers convolution routines. Allocating and copying arrays is allowed.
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
