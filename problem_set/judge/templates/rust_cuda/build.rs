//! Compile the solution's kernels for the GPU. The same file is compiled again for the host in src/lib.rs.
use std::{env, path::PathBuf};
fn main() {
    println!("cargo::rerun-if-changed=kernels");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("kernels.ptx");
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("kernels");
    cuda_builder::CudaBuilder::new(root).copy_to(out).build().unwrap();
}
