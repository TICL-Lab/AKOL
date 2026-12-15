#![allow(non_snake_case)]
use cuda_std::prelude::*;

// One thread per interior cell, one launch per sweep.
#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn sweep(A: *const f64, B: *mut f64, N: i64, ni: i64, nj: i64) {
    let j = (thread::block_idx_x() * thread::block_dim_x() + thread::thread_idx_x()) as i64;
    let i = (thread::block_idx_y() * thread::block_dim_y() + thread::thread_idx_y()) as i64;
    if i < ni && j < nj {
        let p: i64 = (i + 1) * N + j + 1;
        *B.add(p as usize) = 0.2 * (*A.add(p as usize) + *A.add((p - 1) as usize) + *A.add((p + 1) as usize) + *A.add((p + N) as usize) + *A.add((p - N) as usize));
    }
}

// The host half: launches the kernels. The file is compiled once for the GPU and once for the host.
#[cfg(not(target_os = "cuda"))]
mod host {
    use cust::prelude::*;

    #[no_mangle]
    pub unsafe extern "C" fn jacobi_2d_fp64(A: *mut f64, B: *mut f64, N: i64, TSTEPS: i64, workspace: *mut u8, workspace_size: i64) {
        let _ = (workspace, workspace_size);
        let stream = Stream::new(StreamFlags::DEFAULT, None).unwrap();
        let sweep = crate::module().get_function("sweep").unwrap();
        for _t in 0..TSTEPS {
            launch!(sweep<<<(((N - 2) as u32).div_ceil(16), ((N - 2) as u32).div_ceil(16), 1), (16, 16, 1), 0, stream>>>(A, B, N, N - 2, N - 2)).unwrap();
            launch!(sweep<<<(((N - 2) as u32).div_ceil(16), ((N - 2) as u32).div_ceil(16), 1), (16, 16, 1), 0, stream>>>(B, A, N, N - 2, N - 2)).unwrap();
        }
        stream.synchronize().unwrap();
    }
}
