#![allow(non_snake_case)]
use cubecl::{client::Client, prelude::*, server::Handle};

// One launch per line of the definition.
#[cube(launch_unchecked)]
fn rank_two_update(A: &mut [f64], u1: &[f64], u2: &[f64], v1: &[f64], v2: &[f64], N: i64, ni: i64, nj: i64) {
    let j = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as i64;
    let i = (CUBE_POS_Y * CUBE_DIM_Y + UNIT_POS_Y) as i64;
    if i < ni && j < nj {
        A[(i * N + j) as usize] = A[(i * N + j) as usize] + u1[i as usize] * v1[j as usize] + u2[i as usize] * v2[j as usize];
    }
}

#[cube(launch_unchecked)]
fn transposed_product(A: &[f64], x: &mut [f64], y: &[f64], z: &[f64], N: i64, beta: f64, ni: i64) {
    let i = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as i64;
    if i < ni {
        let mut s: f64 = 0.0;
        for j in 0..N {
            s = s + A[(j * N + i) as usize] * y[j as usize];
        }
        x[i as usize] = x[i as usize] + beta * s + z[i as usize];
    }
}

#[cube(launch_unchecked)]
fn product(A: &[f64], w: &mut [f64], x: &[f64], N: i64, alpha: f64, ni: i64) {
    let i = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as i64;
    if i < ni {
        let mut s: f64 = 0.0;
        for j in 0..N {
            s = s + A[(i * N + j) as usize] * x[j as usize];
        }
        w[i as usize] = w[i as usize] + alpha * s;
    }
}

pub fn gemver_fp64(client: &Client, A: &Handle, u1: &Handle, u2: &Handle, v1: &Handle, v2: &Handle, w: &Handle, x: &Handle, y: &Handle, z: &Handle, N: i64, alpha: f64, beta: f64) {
    unsafe {
        rank_two_update::launch_unchecked(
            client,
            CubeCount::Static((N as u32).div_ceil(16), (N as u32).div_ceil(16), 1),
            CubeDim::new_3d(16, 16, 1),
            BufferArg::from_raw_parts(A.clone(), (N * N) as usize),
            BufferArg::from_raw_parts(u1.clone(), (N) as usize),
            BufferArg::from_raw_parts(u2.clone(), (N) as usize),
            BufferArg::from_raw_parts(v1.clone(), (N) as usize),
            BufferArg::from_raw_parts(v2.clone(), (N) as usize),
            N,
            N,
            N,
        );
        transposed_product::launch_unchecked(
            client,
            CubeCount::Static((N as u32).div_ceil(256), 1, 1),
            CubeDim::new_3d(256, 1, 1),
            BufferArg::from_raw_parts(A.clone(), (N * N) as usize),
            BufferArg::from_raw_parts(x.clone(), (N) as usize),
            BufferArg::from_raw_parts(y.clone(), (N) as usize),
            BufferArg::from_raw_parts(z.clone(), (N) as usize),
            N,
            beta,
            N,
        );
        product::launch_unchecked(
            client,
            CubeCount::Static((N as u32).div_ceil(256), 1, 1),
            CubeDim::new_3d(256, 1, 1),
            BufferArg::from_raw_parts(A.clone(), (N * N) as usize),
            BufferArg::from_raw_parts(w.clone(), (N) as usize),
            BufferArg::from_raw_parts(x.clone(), (N) as usize),
            N,
            alpha,
            N,
        );
    }
}
