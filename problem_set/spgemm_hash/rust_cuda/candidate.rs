#![allow(non_snake_case)]
use cuda_std::prelude::*;

// One thread per row keeps a sorted list of the columns found so far.
#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn row_bound(A_indices: *const i64, A_indptr: *const i64, B_indptr: *const i64, bound: *mut i64, N: i64, ni: i64) {
    let i = (thread::block_idx_x() * thread::block_dim_x() + thread::thread_idx_x()) as i64;
    if i < ni {
        let mut n: i64 = 0;
        for p in *A_indptr.add(i as usize)..*A_indptr.add((i + 1) as usize) {
            let j: i64 = *A_indices.add(p as usize);
            n = n + *B_indptr.add((j + 1) as usize) - *B_indptr.add(j as usize);
        }
        *bound.add(i as usize) = (if n < N { n } else { N });
    }
}

#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn running_sum(counts: *const i64, starts: *mut i64, M: i64) {
    let mut total: i64 = 0;
    *starts.add(0) = 0;
    for i in 0..M {
        total = total + *counts.add(i as usize);
        *starts.add((i + 1) as usize) = total;
    }
}

#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn row_columns(A_indices: *const i64, A_indptr: *const i64, B_indices: *const i64, B_indptr: *const i64, starts: *const i64, found: *mut i64, counts: *mut i64, ni: i64) {
    let i = (thread::block_idx_x() * thread::block_dim_x() + thread::thread_idx_x()) as i64;
    if i < ni {
        let base: i64 = *starts.add(i as usize);
        let mut n: i64 = 0;
        for p in *A_indptr.add(i as usize)..*A_indptr.add((i + 1) as usize) {
            let j: i64 = *A_indices.add(p as usize);
            for q in *B_indptr.add(j as usize)..*B_indptr.add((j + 1) as usize) {
                let c: i64 = *B_indices.add(q as usize);
                let mut lo: i64 = 0;
                let mut hi: i64 = n;
                for _probe in 0..32 {
                    if lo < hi {
                        let mid: i64 = (lo + hi) / 2;
                        if *found.add((base + mid) as usize) < c {
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                    }
                }
                let mut fresh: i64 = 1;
                if lo < n {
                    if *found.add((base + lo) as usize) == c {
                        fresh = 0;
                    }
                }
                if fresh == 1 {
                    for m in 0..(n - lo) {
                        *found.add((base + n - m) as usize) = *found.add((base + n - m - 1) as usize);
                    }
                    *found.add((base + lo) as usize) = c;
                    n = n + 1;
                }
            }
        }
        *counts.add(i as usize) = n;
    }
}

#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn copy_row(found: *const i64, starts: *const i64, C_indptr: *const i64, C_indices: *mut i64, ni: i64) {
    let i = (thread::block_idx_x() * thread::block_dim_x() + thread::thread_idx_x()) as i64;
    if i < ni {
        let first: i64 = *C_indptr.add(i as usize);
        for p in 0..(*C_indptr.add((i + 1) as usize) - first) {
            *C_indices.add((first + p) as usize) = *found.add((*starts.add(i as usize) + p) as usize);
        }
    }
}

// The host half: launches the kernels. The file is compiled once for the GPU and once for the host.
#[cfg(not(target_os = "cuda"))]
mod host {
    use cust::prelude::*;

    #[no_mangle]
    pub unsafe extern "C" fn spgemm_hash_csr_fp64(A_indices: *const i64, A_indptr: *const i64, B_indices: *const i64, B_indptr: *const i64, C_indices: *mut i64, C_indptr: *mut i64, K: i64, M: i64, N: i64, nnz_A: i64, nnz_B: i64, nnz_C_cap: i64, workspace: *mut u8, workspace_size: i64) {
        let _ = (workspace, workspace_size);
        let stream = Stream::new(StreamFlags::DEFAULT, None).unwrap();
        let row_bound = crate::module().get_function("row_bound").unwrap();
        let running_sum = crate::module().get_function("running_sum").unwrap();
        let row_columns = crate::module().get_function("row_columns").unwrap();
        let copy_row = crate::module().get_function("copy_row").unwrap();
        let counts = DeviceBuffer::<i64>::uninitialized((M) as usize).unwrap();
        let starts = DeviceBuffer::<i64>::uninitialized((M + 1) as usize).unwrap();
        let found = DeviceBuffer::<i64>::uninitialized((nnz_C_cap) as usize).unwrap();
        launch!(row_bound<<<(M as u32).div_ceil(256), 256, 0, stream>>>(A_indices, A_indptr, B_indptr, counts.as_device_ptr(), N, M)).unwrap();
        launch!(running_sum<<<1, 1, 0, stream>>>(counts.as_device_ptr(), starts.as_device_ptr(), M)).unwrap();
        launch!(row_columns<<<(M as u32).div_ceil(256), 256, 0, stream>>>(A_indices, A_indptr, B_indices, B_indptr, starts.as_device_ptr(), found.as_device_ptr(), counts.as_device_ptr(), M)).unwrap();
        launch!(running_sum<<<1, 1, 0, stream>>>(counts.as_device_ptr(), C_indptr, M)).unwrap();
        launch!(copy_row<<<(M as u32).div_ceil(256), 256, 0, stream>>>(found.as_device_ptr(), starts.as_device_ptr(), C_indptr, C_indices, M)).unwrap();
        stream.synchronize().unwrap();
    }
}
