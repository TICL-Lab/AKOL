## Correctness

A judge you cannot see checks your kernel on fresh inputs, with sizes up to the maximum above. Sizes need not be powers of two or multiples of any block size.

{{TOLERANCE}}

## Rules

- Any method is allowed if it computes the same result, within the tolerance, for every input described above. Reordering operations and changing the data layout inside the call are allowed.
- {{PRECISION}}
- Do not use a library routine that performs the core operation. {{FORBIDDEN}} Allocating and copying arrays is allowed.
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
