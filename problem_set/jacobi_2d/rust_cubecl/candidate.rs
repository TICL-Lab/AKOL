#![allow(non_snake_case)]
use cubecl::{client::Client, prelude::*, server::Handle};

// One thread per interior cell, one launch per sweep.
#[cube(launch_unchecked)]
fn sweep(A: &[f64], B: &mut [f64], N: i64, ni: i64, nj: i64) {
    let j = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as i64;
    let i = (CUBE_POS_Y * CUBE_DIM_Y + UNIT_POS_Y) as i64;
    if i < ni && j < nj {
        let p: i64 = (i + 1) * N + j + 1;
        B[p as usize] = 0.2 * (A[p as usize] + A[(p - 1) as usize] + A[(p + 1) as usize] + A[(p + N) as usize] + A[(p - N) as usize]);
    }
}

pub fn jacobi_2d_fp64(client: &Client, A: &Handle, B: &Handle, N: i64, TSTEPS: i64) {
    unsafe {
        for _t in 0..TSTEPS {
            sweep::launch_unchecked(
                client,
                CubeCount::Static(((N - 2) as u32).div_ceil(16), ((N - 2) as u32).div_ceil(16), 1),
                CubeDim::new_3d(16, 16, 1),
                BufferArg::from_raw_parts(A.clone(), (N * N) as usize),
                BufferArg::from_raw_parts(B.clone(), (N * N) as usize),
                N,
                N - 2,
                N - 2,
            );
            sweep::launch_unchecked(
                client,
                CubeCount::Static(((N - 2) as u32).div_ceil(16), ((N - 2) as u32).div_ceil(16), 1),
                CubeDim::new_3d(16, 16, 1),
                BufferArg::from_raw_parts(B.clone(), (N * N) as usize),
                BufferArg::from_raw_parts(A.clone(), (N * N) as usize),
                N,
                N - 2,
                N - 2,
            );
        }
    }
}
