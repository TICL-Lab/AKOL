label: Rust with rust-cuda
language: Rust
level: explicit
file: candidate.rs
status: in the 2 Dec design
judge: wrapper
---
- Define `#[no_mangle] pub unsafe extern "C" fn {{SYMBOL}}({{ARGS_RS}})`. Pointers are device pointers, and the arrays do not overlap.
- The file is compiled twice: once for the GPU and once for the host. Put host code under `#[cfg(not(target_os = "cuda"))]`. There, `crate::module()` returns your compiled kernels as a `cust` `Module`.
- Write the kernels in Rust with rust-cuda. Do not compile CUDA C strings at run time.
- `workspace` is always null.
- Do not use clocks, sleeps, files, threads, processes or foreign function calls in this file. The judge rejects them.
- `build/` is the project the judge compiles your file in, for your own builds. The judge uses its own copy.
