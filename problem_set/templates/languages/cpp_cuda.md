label: CUDA C++
language: C++
level: explicit
file: candidate.cu
status: in the 2 Dec design
---
- Define `extern "C" void run_{{KERNEL}}({{ARGS_C}})`. Pointers are device pointers.
- Write the kernels yourself in CUDA C++. Inline PTX is allowed.
