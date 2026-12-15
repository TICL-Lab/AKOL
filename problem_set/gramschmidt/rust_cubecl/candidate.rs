#![allow(non_snake_case)]
use cubecl::{client::Client, prelude::*, server::Handle};

// Four launches per column.
#[cube(launch_unchecked)]
fn column_norm(A: &[f64], R: &mut [f64], k: i64, M: i64, N: i64) {
    let mut s: f64 = 0.0;
    for i in 0..M {
        let a: f64 = A[(i * N + k) as usize];
        s = s + a * a;
    }
    R[(k * N + k) as usize] = s.sqrt();
}

#[cube(launch_unchecked)]
fn scale_column(A: &[f64], Q: &mut [f64], R: &[f64], k: i64, N: i64, ni: i64) {
    let i = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as i64;
    if i < ni {
        Q[(i * N + k) as usize] = A[(i * N + k) as usize] / R[(k * N + k) as usize];
    }
}

#[cube(launch_unchecked)]
fn project(A: &[f64], Q: &[f64], R: &mut [f64], k: i64, M: i64, N: i64, nc: i64) {
    let c = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as i64;
    if c < nc {
        let j: i64 = k + 1 + c;
        let mut s: f64 = 0.0;
        for i in 0..M {
            s = s + Q[(i * N + k) as usize] * A[(i * N + j) as usize];
        }
        R[(k * N + j) as usize] = s;
    }
}

#[cube(launch_unchecked)]
fn subtract(A: &mut [f64], Q: &[f64], R: &[f64], k: i64, N: i64, ni: i64, nc: i64) {
    let c = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as i64;
    let i = (CUBE_POS_Y * CUBE_DIM_Y + UNIT_POS_Y) as i64;
    if i < ni && c < nc {
        let j: i64 = k + 1 + c;
        A[(i * N + j) as usize] = A[(i * N + j) as usize] - Q[(i * N + k) as usize] * R[(k * N + j) as usize];
    }
}

pub fn gramschmidt_fp64(client: &Client, A: &Handle, Q: &Handle, R: &Handle, M: i64, N: i64) {
    unsafe {
        for k in 0..N {
            column_norm::launch_unchecked(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_3d(1, 1, 1),
                BufferArg::from_raw_parts(A.clone(), (M * N) as usize),
                BufferArg::from_raw_parts(R.clone(), (N * N) as usize),
                k,
                M,
                N,
            );
            scale_column::launch_unchecked(
                client,
                CubeCount::Static((M as u32).div_ceil(256), 1, 1),
                CubeDim::new_3d(256, 1, 1),
                BufferArg::from_raw_parts(A.clone(), (M * N) as usize),
                BufferArg::from_raw_parts(Q.clone(), (M * N) as usize),
                BufferArg::from_raw_parts(R.clone(), (N * N) as usize),
                k,
                N,
                M,
            );
            if k + 1 < N {
                project::launch_unchecked(
                    client,
                    CubeCount::Static(((N - k - 1) as u32).div_ceil(256), 1, 1),
                    CubeDim::new_3d(256, 1, 1),
                    BufferArg::from_raw_parts(A.clone(), (M * N) as usize),
                    BufferArg::from_raw_parts(Q.clone(), (M * N) as usize),
                    BufferArg::from_raw_parts(R.clone(), (N * N) as usize),
                    k,
                    M,
                    N,
                    N - k - 1,
                );
                subtract::launch_unchecked(
                    client,
                    CubeCount::Static(((N - k - 1) as u32).div_ceil(16), (M as u32).div_ceil(16), 1),
                    CubeDim::new_3d(16, 16, 1),
                    BufferArg::from_raw_parts(A.clone(), (M * N) as usize),
                    BufferArg::from_raw_parts(Q.clone(), (M * N) as usize),
                    BufferArg::from_raw_parts(R.clone(), (N * N) as usize),
                    k,
                    N,
                    M,
                    N - k - 1,
                );
            }
        }
    }
}
