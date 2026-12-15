# Task: make a sparse boolean matrix product fast in Julia with KernelAbstractions

You are optimizing one GPU kernel. `problem_set/spgemm_hash/julia_ka/candidate.jl` starts as a correct but naive version. Edit only that file.

## What to compute

Compute the pattern of `C = A * B`, where `A` is M x K, `B` is K x N, and both are in CSR form without values:

    column c is in row i of C  when some column j is in row i of A and c is in row j of B

- Row `i` of `A` is `A_indices[A_indptr[i] .. A_indptr[i+1]-1]`, and the same for `B`. No row repeats a column. The inputs must not change.
- Write `C` in CSR form. Within each row, columns must be distinct and ascending. `C_indptr` has M+1 entries and starts at 0.
- `C_indices` has room for `C_capacity` entries, which is always enough. Entries after the last one used must keep their input value, -1.
- For each row of `A`, the rows of `B` it selects hold at most 4096 entries in total, counting repeats. Rows can be empty, and their columns can be scattered, banded or clustered.

**Maximum size:** M = K = N = 262144, with 3670016 entries in A and 4194304 in B.

## Interface

- Define `run_spgemm_hash!(A_indices::CuVector{Int64}, A_indptr::CuVector{Int64}, B_indices::CuVector{Int64}, B_indptr::CuVector{Int64}, C_indices::CuVector{Int64}, C_indptr::CuVector{Int64}, M::Int64, K::Int64, N::Int64, C_capacity::Int64)`. The scored backend is `CUDABackend()`.
- Write the kernels with `@kernel`. Stay portable: do not use CUDA-only intrinsics. A whole-array broadcast or `mapreduce` cannot be the kernel.
- The formulas use 0-based indices. Shift them for Julia.
- Two-dimensional arrays are flat and row-major in every language: element `[i,j]` of an array with `n` columns is at 0-based position `i*n + j`.
- Keep this name and argument order.

## Correctness

A judge you cannot see checks your kernel on fresh inputs, with sizes up to the maximum above. Sizes need not be powers of two or multiples of any block size.

All outputs are integers and must match exactly.

## Rules

- Any method is allowed if it computes the same result, within the tolerance, for every input described above. Reordering operations and changing the data layout inside the call are allowed.
- Narrower integers inside the kernel are allowed if the result stays exact for every allowed input. The outputs stay Int64.
- Do not use a library routine that performs the core operation. This covers cuSPARSE, its Julia wrappers, PyTorch sparse products, and library scans, sorts and hash tables. Built-in operations that run inside your own kernel are allowed. Allocating and copying arrays is allowed.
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
