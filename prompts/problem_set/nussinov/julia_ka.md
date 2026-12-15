# Task: make an RNA folding score table fast in Julia with KernelAbstractions

You are optimizing one GPU kernel. `problem_set/nussinov/julia_ka/candidate.jl` starts as a correct but naive version. Edit only that file.

## What to compute

Fill the part of the N x N table above the diagonal. For `i = N-1 .. 0`, and for `j = i+1 .. N-1`, `table[i,j]` becomes the maximum of:

    table[i,j]                                  its input value
    table[i,j-1]
    table[i+1,j]
    table[i+1,j-1] + match(i,j)                 match is 0 when j = i+1
    table[i,k] + table[k+1,j]                   for every k with i < k < j

`match(i,j)` is `pair_bonus` when `seq[i] + seq[j] == complement_sum`, and 0 otherwise.

- Values on the right are final values whenever the loop order above has already computed them.
- `seq` has N values from 0 to 3. `table` starts at zero. Entries on and below the diagonal must not change.
- `complement_sum` is 3 and `pair_bonus` is 1, but read them from the arguments.

**Maximum size:** N = 4020.

## Interface

- Define `run_nussinov!(seq::CuVector{Int32}, table::CuVector{Int32}, N::Int64, complement_sum::Int32, pair_bonus::Int32)`. The scored backend is `CUDABackend()`.
- Write the kernels with `@kernel`. Stay portable: do not use CUDA-only intrinsics. A whole-array broadcast or `mapreduce` cannot be the kernel.
- The formulas use 0-based indices. Shift them for Julia.
- Two-dimensional arrays are flat and row-major in every language: element `[i,j]` of an array with `n` columns is at 0-based position `i*n + j`.
- Keep this name and argument order.

## Correctness

A judge you cannot see checks your kernel on fresh inputs, with sizes up to the maximum above. Sizes need not be powers of two or multiples of any block size.

All outputs are integers and must match exactly.

## Rules

- Any method is allowed if it computes the same result, within the tolerance, for every input described above. Reordering operations and changing the data layout inside the call are allowed.
- Narrower integers inside the kernel are allowed if the result stays exact for every allowed input. The output stays Int32.
- Do not use a library routine that performs the core operation. No common GPU library provides this one. Allocating and copying arrays is allowed.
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
