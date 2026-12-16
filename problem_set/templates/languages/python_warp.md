label: Python with NVIDIA Warp
language: Python
level: explicit
file: candidate.py
status: proposed
judge: native: `python` on the GPU
---
- Define `{{PYNAME}}({{PYARGS}})`. Arrays are CuPy arrays already on the GPU; wrap them in Warp arrays without copying.
- Write the outputs ({{OUTPUTS}}) in place and return `None`.
- Write the kernels with `@wp.kernel`. Do not embed native CUDA code.
- Import only `warp`, `cupy`, `numpy`, `math`, `functools`, `typing` and `dataclasses`. Do not use files, `getattr`, `eval` or `exec` in this file. The judge rejects them.
