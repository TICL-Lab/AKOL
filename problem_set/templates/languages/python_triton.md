label: Python with Triton
language: Python
level: higher
file: candidate.py
status: track exists for Gray-Scott
---
- Define `run_{{KERNEL}}({{ARGS_PY}})`. Arrays are one-dimensional `torch` tensors on the GPU.
- Write the kernels with `@triton.jit`. Use PyTorch only to allocate and copy buffers.
