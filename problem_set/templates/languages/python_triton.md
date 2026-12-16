label: Python with Triton
language: Python
level: higher
file: candidate.py
status: track exists for Gray-Scott
judge: native: `triton-device`
---
- Define `{{PYNAME}}({{PYARGS}})`. Arrays are CuPy arrays already on the GPU; `torch.as_tensor(a)` wraps one without copying.
- Write the outputs ({{OUTPUTS}}) in place and return `None`.
- Write the kernels with `@triton.jit`. Use PyTorch only to allocate and copy buffers.
- Import only `torch`, `triton`, `cupy`, `numpy`, `math`, `functools`, `typing` and `dataclasses`. Do not use files, `getattr`, `eval` or `exec` in this file. The judge rejects them.
