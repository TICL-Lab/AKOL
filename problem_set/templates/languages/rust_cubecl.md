label: Rust with CubeCL
language: Rust
level: higher
file: candidate.rs
status: track exists for Gray-Scott
judge: wrapper
---
- Define `pub fn {{SYMBOL}}(client: &Client, {{ARGS_CUBE}})`. `Client` and `Handle` come from `cubecl::client` and `cubecl::server`. The handles refer to arrays already on the GPU.
- Write the kernels with `#[cube]`. Do not add a separate CUDA C kernel.
- Do not use clocks, sleeps, files, threads, processes or foreign function calls in this file. The judge rejects them.
- `build/` is the project the judge compiles your file in, for your own builds. The judge uses its own copy.
