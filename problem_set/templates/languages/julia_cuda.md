label: Julia with CUDA.jl
language: Julia
level: explicit
file: candidate.jl
status: track exists for Gray-Scott
judge: adapter needed
---
- Define `{{SYMBOL}}!({{ARGS_JL}})`.
- Write explicit kernels and launch them with `@cuda`. A whole-array broadcast or `mapreduce` cannot be the kernel.
- The formulas use 0-based indices. Shift them for Julia.
