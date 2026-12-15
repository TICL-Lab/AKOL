label: Rust with rust-cuda
language: Rust
level: explicit
file: candidate.rs
status: in the 2 Dec design
judge: adapter needed
---
- Define `#[no_mangle] pub unsafe extern "C" fn {{SYMBOL}}({{ARGS_RS}})`. Pointers are device pointers, and the arrays do not overlap.
- Write the kernels in Rust with rust-cuda. Do not compile CUDA C strings at run time.
- `workspace` is null unless you ask for untimed scratch memory by adding `"workspace_bytes": <count>` to the request.
