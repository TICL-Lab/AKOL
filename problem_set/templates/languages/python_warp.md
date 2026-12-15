label: Python with NVIDIA Warp
language: Python
level: explicit
file: candidate.py
status: proposed
---
- Define `run_{{KERNEL}}({{ARGS_N}})`, with the arguments in this order. Arrays are one-dimensional `warp.array` objects on the GPU.
- Write the kernels with `@wp.kernel`. Do not embed native CUDA code.
