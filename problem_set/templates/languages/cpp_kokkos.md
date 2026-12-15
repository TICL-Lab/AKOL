label: C++ with Kokkos
language: C++
level: higher
file: candidate.cpp
status: proposed
---
- Define `extern "C" void run_{{KERNEL}}({{ARGS_C}})`. Pointers are device pointers; wrap them in unmanaged Views.
- Write the kernels with Kokkos parallel patterns on its CUDA backend. Do not write CUDA kernels or use CUDA-only intrinsics.
