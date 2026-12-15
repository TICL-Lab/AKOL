label: C++ with Kokkos
language: C++
level: higher
file: candidate.cpp
status: proposed
judge: adapter needed
---
- Define `extern "C" void {{SYMBOL}}({{ARGS_C}})`. Pointers are device pointers, and the arrays do not overlap; wrap them in unmanaged Views.
- Write the kernels with Kokkos parallel patterns on its CUDA backend. Do not write CUDA kernels or use CUDA-only intrinsics.
- `workspace` is null unless you ask for untimed scratch memory by adding `"workspace_bytes": <count>` to the request.
