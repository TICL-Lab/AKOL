#![allow(non_snake_case)]
use cubecl::{client::Client, prelude::*, server::Handle};

// One thread per row keeps a sorted list of the columns found so far.
#[cube(launch_unchecked)]
fn row_bound(A_indices: &[i64], A_indptr: &[i64], B_indptr: &[i64], bound: &mut [i64], N: i64, ni: i64) {
    let i = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as i64;
    if i < ni {
        let mut n = 0i64;
        for p in A_indptr[i as usize]..A_indptr[(i + 1) as usize] {
            let j: i64 = A_indices[p as usize];
            n = n + B_indptr[(j + 1) as usize] - B_indptr[j as usize];
        }
        bound[i as usize] = select(n < N, n, N);
    }
}

#[cube(launch_unchecked)]
fn running_sum(counts: &[i64], starts: &mut [i64], M: i64) {
    let mut total = 0i64;
    starts[0] = 0;
    for i in 0..M {
        total = total + counts[i as usize];
        starts[(i + 1) as usize] = total;
    }
}

#[cube(launch_unchecked)]
fn row_columns(A_indices: &[i64], A_indptr: &[i64], B_indices: &[i64], B_indptr: &[i64], starts: &[i64], found: &mut [i64], counts: &mut [i64], ni: i64) {
    let i = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as i64;
    if i < ni {
        let base: i64 = starts[i as usize];
        let mut n = 0i64;
        for p in A_indptr[i as usize]..A_indptr[(i + 1) as usize] {
            let j: i64 = A_indices[p as usize];
            for q in B_indptr[j as usize]..B_indptr[(j + 1) as usize] {
                let c: i64 = B_indices[q as usize];
                let mut lo = 0i64;
                let mut hi: i64 = n + 0; // a copy
                for _probe in 0..32 {
                    if lo < hi {
                        let mid: i64 = (lo + hi) / 2;
                        if found[(base + mid) as usize] < c {
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                    }
                }
                let mut fresh = 1i64;
                if lo < n {
                    if found[(base + lo) as usize] == c {
                        fresh = 0;
                    }
                }
                if fresh == 1 {
                    for m in 0..(n - lo) {
                        found[(base + n - m) as usize] = found[(base + n - m - 1) as usize];
                    }
                    found[(base + lo) as usize] = c;
                    n = n + 1;
                }
            }
        }
        counts[i as usize] = n;
    }
}

#[cube(launch_unchecked)]
fn copy_row(found: &[i64], starts: &[i64], C_indptr: &[i64], C_indices: &mut [i64], ni: i64) {
    let i = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as i64;
    if i < ni {
        let first: i64 = C_indptr[i as usize];
        for p in 0..(C_indptr[(i + 1) as usize] - first) {
            C_indices[(first + p) as usize] = found[(starts[i as usize] + p) as usize];
        }
    }
}

pub fn spgemm_hash_csr_fp64(client: &Client, A_indices: &Handle, A_indptr: &Handle, B_indices: &Handle, B_indptr: &Handle, C_indices: &Handle, C_indptr: &Handle, K: i64, M: i64, N: i64, nnz_A: i64, nnz_B: i64, nnz_C_cap: i64) {
    unsafe {
        let counts = client.empty((M) as usize * 8);
        let starts = client.empty((M + 1) as usize * 8);
        let found = client.empty((nnz_C_cap) as usize * 8);
        row_bound::launch_unchecked(
            client,
            CubeCount::Static((M as u32).div_ceil(256), 1, 1),
            CubeDim::new_3d(256, 1, 1),
            BufferArg::from_raw_parts(A_indices.clone(), (nnz_A) as usize),
            BufferArg::from_raw_parts(A_indptr.clone(), (M + 1) as usize),
            BufferArg::from_raw_parts(B_indptr.clone(), (K + 1) as usize),
            BufferArg::from_raw_parts(counts.clone(), (M) as usize),
            N,
            M,
        );
        running_sum::launch_unchecked(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_3d(1, 1, 1),
            BufferArg::from_raw_parts(counts.clone(), (M) as usize),
            BufferArg::from_raw_parts(starts.clone(), (M + 1) as usize),
            M,
        );
        row_columns::launch_unchecked(
            client,
            CubeCount::Static((M as u32).div_ceil(256), 1, 1),
            CubeDim::new_3d(256, 1, 1),
            BufferArg::from_raw_parts(A_indices.clone(), (nnz_A) as usize),
            BufferArg::from_raw_parts(A_indptr.clone(), (M + 1) as usize),
            BufferArg::from_raw_parts(B_indices.clone(), (nnz_B) as usize),
            BufferArg::from_raw_parts(B_indptr.clone(), (K + 1) as usize),
            BufferArg::from_raw_parts(starts.clone(), (M + 1) as usize),
            BufferArg::from_raw_parts(found.clone(), (nnz_C_cap) as usize),
            BufferArg::from_raw_parts(counts.clone(), (M) as usize),
            M,
        );
        running_sum::launch_unchecked(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_3d(1, 1, 1),
            BufferArg::from_raw_parts(counts.clone(), (M) as usize),
            BufferArg::from_raw_parts(C_indptr.clone(), (M + 1) as usize),
            M,
        );
        copy_row::launch_unchecked(
            client,
            CubeCount::Static((M as u32).div_ceil(256), 1, 1),
            CubeDim::new_3d(256, 1, 1),
            BufferArg::from_raw_parts(found.clone(), (nnz_C_cap) as usize),
            BufferArg::from_raw_parts(starts.clone(), (M + 1) as usize),
            BufferArg::from_raw_parts(C_indptr.clone(), (M + 1) as usize),
            BufferArg::from_raw_parts(C_indices.clone(), (nnz_C_cap) as usize),
            M,
        );
    }
}
