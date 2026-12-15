label: Rust with rust-cuda
language: Rust
level: explicit
file: candidate.rs
status: in the 2 Dec design
---
- Define `pub unsafe fn run_{{KERNEL}}({{ARGS_RS}})`. Pointers are device pointers.
- Write the kernels in Rust with rust-cuda. Do not compile CUDA C strings at run time.
