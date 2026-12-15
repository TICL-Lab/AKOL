#![allow(non_snake_case)]
use cuda_std::prelude::*;

// Solve one unknown, then remove it from every later row.
#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn copy_vector(b: *const f64, r: *mut f64, ni: i64) {
    let i = (thread::block_idx_x() * thread::block_dim_x() + thread::thread_idx_x()) as i64;
    if i < ni {
        *r.add(i as usize) = *b.add(i as usize);
    }
}

#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn solve_row(L: *const f64, r: *const f64, x: *mut f64, j: i64, N: i64) {
    *x.add(j as usize) = *r.add(j as usize) / *L.add((j * N + j) as usize);
}

#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn eliminate(L: *const f64, r: *mut f64, x: *const f64, j: i64, N: i64, nc: i64) {
    let c = (thread::block_idx_x() * thread::block_dim_x() + thread::thread_idx_x()) as i64;
    if c < nc {
        let i: i64 = j + 1 + c;
        *r.add(i as usize) = *r.add(i as usize) - *L.add((i * N + j) as usize) * *x.add(j as usize);
    }
}

// The host half: launches the kernels. The file is compiled once for the GPU and once for the host.
#[cfg(not(target_os = "cuda"))]
mod host {
    use cust::prelude::*;

    #[no_mangle]
    pub unsafe extern "C" fn trisolv_fp64(L: *const f64, b: *const f64, x: *mut f64, N: i64, workspace: *mut u8, workspace_size: i64) {
        let _ = (workspace, workspace_size);
        let stream = Stream::new(StreamFlags::DEFAULT, None).unwrap();
        let copy_vector = crate::module().get_function("copy_vector").unwrap();
        let solve_row = crate::module().get_function("solve_row").unwrap();
        let eliminate = crate::module().get_function("eliminate").unwrap();
        let r = DeviceBuffer::<f64>::uninitialized((N) as usize).unwrap();
        launch!(copy_vector<<<(N as u32).div_ceil(256), 256, 0, stream>>>(b, r.as_device_ptr(), N)).unwrap();
        for j in 0..N {
            launch!(solve_row<<<1, 1, 0, stream>>>(L, r.as_device_ptr(), x, j, N)).unwrap();
            if j + 1 < N {
                launch!(eliminate<<<((N - j - 1) as u32).div_ceil(256), 256, 0, stream>>>(L, r.as_device_ptr(), x, j, N, N - j - 1)).unwrap();
            }
        }
        stream.synchronize().unwrap();
    }
}
