label: CUDA C++
language: C++
level: explicit
file: candidate.cu
status: in the 2 Dec design
judge: native: `cuda`
---
- Define `extern "C" void {{SYMBOL}}({{ARGS_C}})`. Pointers are device pointers, and the arrays do not overlap.
- Write the kernels yourself, strictly in CUDA C++. Inline PTX and SASS are not allowed: no `asm` statements. Documented CUDA C++ intrinsics are allowed.
- `workspace` is null unless you ask for untimed scratch memory by adding `"workspace_bytes": <count>` to the request.
