use cuda_std::prelude::*;

/// One thread per element of C.
#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn gemm_kernel(a: *const f64, b: *const f64, c: *mut f64, ni: usize, nj: usize, nk: usize, alpha: f64, beta: f64) {
    let i = (thread::block_idx_y() * thread::block_dim_y() + thread::thread_idx_y()) as usize;
    let j = (thread::block_idx_x() * thread::block_dim_x() + thread::thread_idx_x()) as usize;
    if i < ni && j < nj {
        let mut s = 0.0f64;
        for k in 0..nk {
            s += *a.add(i * nk + k) * *b.add(k * nj + j);
        }
        let out = c.add(i * nj + j);
        *out = beta * *out + alpha * s;
    }
}

// The host half: launches the kernel. The file is compiled once for the GPU and once for the host.
#[cfg(not(target_os = "cuda"))]
mod host {
    use cust::prelude::*;

    #[no_mangle]
    pub unsafe extern "C" fn gemm_fp64(A: *const f64, B: *const f64, C: *mut f64, NI: i64, NJ: i64, NK: i64, alpha: f64, beta: f64, workspace: *mut u8, workspace_size: i64) {
        let _ = (workspace, workspace_size);
        let kernel = crate::module().get_function("gemm_kernel").unwrap();
        let stream = Stream::new(StreamFlags::DEFAULT, None).unwrap();
        let grid = ((NJ as u32).div_ceil(16), (NI as u32).div_ceil(16), 1);
        launch!(kernel<<<grid, (16, 16, 1), 0, stream>>>(A, B, C, NI as usize, NJ as usize, NK as usize, alpha, beta)).unwrap();
        stream.synchronize().unwrap();
    }
}
