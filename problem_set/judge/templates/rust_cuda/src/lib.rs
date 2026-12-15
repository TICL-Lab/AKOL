//! Host half. `crate::module()` returns the solution's compiled kernels.
use cust::{context::Context, device::Device, module::Module};
use std::sync::OnceLock;
#[path = "../kernels/src/lib.rs"]
mod candidate;
static STATE: OnceLock<(Context, Module)> = OnceLock::new();
/// Use the GPU context the judge already uses, and load the kernels once, before any timing.
#[no_mangle]
pub extern "C" fn akol_init() {
    STATE.get_or_init(|| {
        cust::init(cust::CudaFlags::empty()).unwrap();
        let context = Context::new(Device::get_device(0).unwrap()).unwrap();
        (context, Module::from_ptx(include_str!(concat!(env!("OUT_DIR"), "/kernels.ptx")), &[]).unwrap())
    });
}
pub fn module() -> &'static Module { &STATE.get().expect("akol_init runs first").1 }
