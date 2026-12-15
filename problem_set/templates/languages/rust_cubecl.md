label: Rust with CubeCL
language: Rust
level: higher
file: candidate.rs
status: track exists for Gray-Scott
judge: adapter needed
---
- Define `{{SYMBOL}}` with the arguments in this order: {{ARGS_N}}. Arrays are CubeCL buffer handles on the CUDA runtime.
- Write the kernels with `#[cube]`. Do not add a separate CUDA C kernel.
