//! CubeCL allocates its own buffers and has no public way to use outside memory. The patched cubecl-cuda (see
//! ../../cubecl-cuda.patch) redirects a buffer to the judge's array, so nothing is copied inside the timed call.
use cubecl::{client::Client, cuda::{adopted, CudaRuntime}, server::Handle, __private::Runtime};
use std::sync::OnceLock;
mod candidate;
include!("entry.rs");
static CLIENT: OnceLock<Client> = OnceLock::new();
fn client() -> &'static Client { CLIENT.get_or_init(|| cubecl::Device::cuda(0).unwrap().client()) }
#[no_mangle]
pub extern "C" fn akol_init() { client(); }
fn adopt(client: &Client, outside: u64, bytes: usize) -> Handle {
    let handle = client.empty(bytes);
    let own = client.get_resource::<<CudaRuntime as Runtime>::Server>(handle.clone()).unwrap().resource().ptr;
    adopted::add(own, bytes as u64, outside);
    handle
}
/// Wait for the solution's work, then forget the redirections.
fn release(client: &Client) { pollster::block_on(client.sync()).unwrap(); adopted::clear(); }
