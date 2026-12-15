#![allow(non_snake_case)]
use cuda_std::prelude::*;

// One launch per line of the definition.
#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn rank_two_update(A: *mut f64, u1: *const f64, u2: *const f64, v1: *const f64, v2: *const f64, N: i64, ni: i64, nj: i64) {
    let j = (thread::block_idx_x() * thread::block_dim_x() + thread::thread_idx_x()) as i64;
    let i = (thread::block_idx_y() * thread::block_dim_y() + thread::thread_idx_y()) as i64;
    if i < ni && j < nj {
        *A.add((i * N + j) as usize) = *A.add((i * N + j) as usize) + *u1.add(i as usize) * *v1.add(j as usize) + *u2.add(i as usize) * *v2.add(j as usize);
    }
}

#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn transposed_product(A: *const f64, x: *mut f64, y: *const f64, z: *const f64, N: i64, beta: f64, ni: i64) {
    let i = (thread::block_idx_x() * thread::block_dim_x() + thread::thread_idx_x()) as i64;
    if i < ni {
        let mut s: f64 = 0.0;
        for j in 0..N {
            s = s + *A.add((j * N + i) as usize) * *y.add(j as usize);
        }
        *x.add(i as usize) = *x.add(i as usize) + beta * s + *z.add(i as usize);
    }
}

#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn product(A: *const f64, w: *mut f64, x: *const f64, N: i64, alpha: f64, ni: i64) {
    let i = (thread::block_idx_x() * thread::block_dim_x() + thread::thread_idx_x()) as i64;
    if i < ni {
        let mut s: f64 = 0.0;
        for j in 0..N {
            s = s + *A.add((i * N + j) as usize) * *x.add(j as usize);
        }
        *w.add(i as usize) = *w.add(i as usize) + alpha * s;
    }
}

// The host half: launches the kernels. The file is compiled once for the GPU and once for the host.
#[cfg(not(target_os = "cuda"))]
mod host {
    use cust::prelude::*;

    #[no_mangle]
    pub unsafe extern "C" fn gemver_fp64(A: *mut f64, u1: *const f64, u2: *const f64, v1: *const f64, v2: *const f64, w: *mut f64, x: *mut f64, y: *const f64, z: *const f64, N: i64, alpha: f64, beta: f64, workspace: *mut u8, workspace_size: i64) {
        let _ = (workspace, workspace_size);
        let stream = Stream::new(StreamFlags::DEFAULT, None).unwrap();
        let rank_two_update = crate::module().get_function("rank_two_update").unwrap();
        let transposed_product = crate::module().get_function("transposed_product").unwrap();
        let product = crate::module().get_function("product").unwrap();
        launch!(rank_two_update<<<((N as u32).div_ceil(16), (N as u32).div_ceil(16), 1), (16, 16, 1), 0, stream>>>(A, u1, u2, v1, v2, N, N, N)).unwrap();
        launch!(transposed_product<<<(N as u32).div_ceil(256), 256, 0, stream>>>(A, x, y, z, N, beta, N)).unwrap();
        launch!(product<<<(N as u32).div_ceil(256), 256, 0, stream>>>(A, w, x, N, alpha, N)).unwrap();
        stream.synchronize().unwrap();
    }
}
