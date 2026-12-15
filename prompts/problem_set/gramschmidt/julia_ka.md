# Task: make a QR factorization fast in Julia with KernelAbstractions

You are optimizing one GPU kernel. `problem_set/gramschmidt/julia_ka/candidate.jl` starts as a correct but naive version. Edit only that file.

## What to compute

Factorize the M x N matrix `A` (M >= N) into `Q` and `R`. For `k = 0 .. N-1`, in order:

    R[k,k] = sqrt(sum over i of A[i,k]^2)
    Q[i,k] = A[i,k] / R[k,k]                        for all i
    R[k,j] = sum over i of Q[i,k] * A[i,j]          for all j > k
    A[i,j] = A[i,j] - Q[i,k] * R[k,j]               for all i, and all j > k

- `A` and `Q` are M x N and `R` is N x N.
- `Q`, `R` and the final `A` are all outputs. Entries of `R` below the diagonal keep their input value.
- `A` has full column rank.

**Maximum size:** M = 3290, N = 2820.

## Interface

- Define `run_gramschmidt!(A::CuVector{Float64}, Q::CuVector{Float64}, R::CuVector{Float64}, M::Int64, N::Int64)`. The scored backend is `CUDABackend()`.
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
- Do not use a library routine that performs the core operation. This covers cuSOLVER, MAGMA, and the QR, Cholesky and matrix-product routines of cuBLAS, CUDA.jl and PyTorch. Allocating and copying arrays is allowed.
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
