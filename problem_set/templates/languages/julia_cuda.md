label: Julia with CUDA.jl
language: Julia
level: explicit
file: candidate.jl
status: track exists for Gray-Scott
judge: wrapper
---
- Define `{{SYMBOL}}!({{ARGS_JL}})`.
- Write explicit kernels and launch them with `@cuda`. A whole-array broadcast or `mapreduce` cannot be the kernel.
- The formulas use 0-based indices. Shift them for Julia.
- Do not use clocks, sleeps, files, threads, processes or foreign function calls in this file. The judge rejects them.
