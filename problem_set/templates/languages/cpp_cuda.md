label: CUDA C++
language: C++
level: explicit
file: candidate.cu
status: in the 2 Dec design
judge: native: `cuda`
---
- Define `extern "C" void {{SYMBOL}}({{ARGS_C}})`. Pointers are device pointers, and the arrays do not overlap.
- Write the kernels yourself, strictly in CUDA C++. Inline PTX and SASS are not allowed: no `asm` statements. Documented CUDA C++ intrinsics are allowed.
- `workspace` is always null.
- Do not use files, processes or run-time loading in this file. The judge rejects them.
