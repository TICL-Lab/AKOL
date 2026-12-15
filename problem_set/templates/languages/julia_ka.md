label: Julia with KernelAbstractions
language: Julia
level: higher
file: candidate.jl
status: track exists for Gray-Scott
judge: adapter needed
---
- Define `{{SYMBOL}}!({{ARGS_JL}})`. The scored backend is `CUDABackend()`.
- Write the kernels with `@kernel`. Stay portable: do not use CUDA-only intrinsics. A whole-array broadcast or `mapreduce` cannot be the kernel.
- The formulas use 0-based indices. Shift them for Julia.
