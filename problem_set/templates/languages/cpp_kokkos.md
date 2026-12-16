label: C++ with Kokkos
language: C++
level: higher
file: candidate.cpp
status: proposed
judge: wrapper
---
- Define `extern "C" void {{SYMBOL}}({{ARGS_C}})`. Pointers are device pointers, and the arrays do not overlap; wrap them in unmanaged Views.
- Write the kernels with Kokkos parallel patterns on its CUDA backend. Do not write CUDA kernels or use CUDA-only intrinsics.
- `workspace` is always null.
- Do not use clocks, sleeps, files, threads, processes or foreign function calls in this file. The judge rejects them.
- `build/` is the project the judge compiles your file in, for your own builds. The judge uses its own copy.
