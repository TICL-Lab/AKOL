#![allow(non_snake_case)]
use cuda_std::prelude::*;
#[cfg(target_os = "cuda")]
use cuda_std::GpuFloat; // sqrt on the GPU

// Four launches per column.
#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn column_norm(A: *const f64, R: *mut f64, k: i64, M: i64, N: i64) {
    let mut s: f64 = 0.0;
    for i in 0..M {
        let a: f64 = *A.add((i * N + k) as usize);
        s = s + a * a;
    }
    *R.add((k * N + k) as usize) = s.sqrt();
}

#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn scale_column(A: *const f64, Q: *mut f64, R: *const f64, k: i64, N: i64, ni: i64) {
    let i = (thread::block_idx_x() * thread::block_dim_x() + thread::thread_idx_x()) as i64;
    if i < ni {
        *Q.add((i * N + k) as usize) = *A.add((i * N + k) as usize) / *R.add((k * N + k) as usize);
    }
}

#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn project(A: *const f64, Q: *const f64, R: *mut f64, k: i64, M: i64, N: i64, nc: i64) {
    let c = (thread::block_idx_x() * thread::block_dim_x() + thread::thread_idx_x()) as i64;
    if c < nc {
        let j: i64 = k + 1 + c;
        let mut s: f64 = 0.0;
        for i in 0..M {
            s = s + *Q.add((i * N + k) as usize) * *A.add((i * N + j) as usize);
        }
        *R.add((k * N + j) as usize) = s;
    }
}

#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn subtract(A: *mut f64, Q: *const f64, R: *const f64, k: i64, N: i64, ni: i64, nc: i64) {
    let c = (thread::block_idx_x() * thread::block_dim_x() + thread::thread_idx_x()) as i64;
    let i = (thread::block_idx_y() * thread::block_dim_y() + thread::thread_idx_y()) as i64;
    if i < ni && c < nc {
        let j: i64 = k + 1 + c;
        *A.add((i * N + j) as usize) = *A.add((i * N + j) as usize) - *Q.add((i * N + k) as usize) * *R.add((k * N + j) as usize);
    }
}

// The host half: launches the kernels. The file is compiled once for the GPU and once for the host.
#[cfg(not(target_os = "cuda"))]
mod host {
    use cust::prelude::*;

    #[no_mangle]
    pub unsafe extern "C" fn gramschmidt_fp64(A: *mut f64, Q: *mut f64, R: *mut f64, M: i64, N: i64, workspace: *mut u8, workspace_size: i64) {
        let _ = (workspace, workspace_size);
        let stream = Stream::new(StreamFlags::DEFAULT, None).unwrap();
        let column_norm = crate::module().get_function("column_norm").unwrap();
        let scale_column = crate::module().get_function("scale_column").unwrap();
        let project = crate::module().get_function("project").unwrap();
        let subtract = crate::module().get_function("subtract").unwrap();
        for k in 0..N {
            launch!(column_norm<<<1, 1, 0, stream>>>(A, R, k, M, N)).unwrap();
            launch!(scale_column<<<(M as u32).div_ceil(256), 256, 0, stream>>>(A, Q, R, k, N, M)).unwrap();
            if k + 1 < N {
                launch!(project<<<((N - k - 1) as u32).div_ceil(256), 256, 0, stream>>>(A, Q, R, k, M, N, N - k - 1)).unwrap();
                launch!(subtract<<<(((N - k - 1) as u32).div_ceil(16), (M as u32).div_ceil(16), 1), (16, 16, 1), 0, stream>>>(A, Q, R, k, N, M, N - k - 1)).unwrap();
            }
        }
        stream.synchronize().unwrap();
    }
}
