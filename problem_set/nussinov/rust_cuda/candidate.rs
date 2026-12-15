#![allow(non_snake_case)]
use cuda_std::prelude::*;

// One launch per diagonal, j = i + d.
#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn diagonal(seq: *const i32, table: *mut i32, d: i64, N: i64, complement_sum: i64, bonus: i64, ni: i64) {
    let i = (thread::block_idx_x() * thread::block_dim_x() + thread::thread_idx_x()) as i64;
    if i < ni {
        let j: i64 = i + d;
        let pair: i64 = (*seq.add(i as usize)) as i64 + (*seq.add(j as usize)) as i64;
        let gain: i32 = (if pair == complement_sum { bonus } else { 0 }) as i32;
        let mut best: i32 = (*table.add((i * N + j) as usize)).max(*table.add((i * N + j - 1) as usize));
        best = best.max(*table.add(((i + 1) * N + j) as usize));
        best = best.max(*table.add(((i + 1) * N + j - 1) as usize) + gain);
        for m in 1..d {
            best = best.max(*table.add((i * N + i + m) as usize) + *table.add(((i + m + 1) * N + j) as usize));
        }
        *table.add((i * N + j) as usize) = best;
    }
}

// The host half: launches the kernels. The file is compiled once for the GPU and once for the host.
#[cfg(not(target_os = "cuda"))]
mod host {
    use cust::prelude::*;

    #[no_mangle]
    pub unsafe extern "C" fn nussinov_fp64(seq: *const i32, table: *mut i32, N: i64, complement_sum: i64, pair_bonus: i64, workspace: *mut u8, workspace_size: i64) {
        let _ = (workspace, workspace_size);
        let stream = Stream::new(StreamFlags::DEFAULT, None).unwrap();
        let diagonal = crate::module().get_function("diagonal").unwrap();
        if 1 < N {
            launch!(diagonal<<<((N - 1) as u32).div_ceil(256), 256, 0, stream>>>(seq, table, 1i64, N, complement_sum, 0i64, N - 1)).unwrap();
        }
        for d in 2..N {
            launch!(diagonal<<<((N - d) as u32).div_ceil(256), 256, 0, stream>>>(seq, table, d, N, complement_sum, pair_bonus, N - d)).unwrap();
        }
        stream.synchronize().unwrap();
    }
}
