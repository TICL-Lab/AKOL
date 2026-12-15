#![allow(non_snake_case)]
use cubecl::{client::Client, prelude::*, server::Handle};

// Solve one unknown, then remove it from every later row.
#[cube(launch_unchecked)]
fn copy_vector(b: &[f64], r: &mut [f64], ni: i64) {
    let i = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as i64;
    if i < ni {
        r[i as usize] = b[i as usize];
    }
}

#[cube(launch_unchecked)]
fn solve_row(L: &[f64], r: &[f64], x: &mut [f64], j: i64, N: i64) {
    x[j as usize] = r[j as usize] / L[(j * N + j) as usize];
}

#[cube(launch_unchecked)]
fn eliminate(L: &[f64], r: &mut [f64], x: &[f64], j: i64, N: i64, nc: i64) {
    let c = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as i64;
    if c < nc {
        let i: i64 = j + 1 + c;
        r[i as usize] = r[i as usize] - L[(i * N + j) as usize] * x[j as usize];
    }
}

pub fn trisolv_fp64(client: &Client, L: &Handle, b: &Handle, x: &Handle, N: i64) {
    unsafe {
        let r = client.empty((N) as usize * 8);
        copy_vector::launch_unchecked(
            client,
            CubeCount::Static((N as u32).div_ceil(256), 1, 1),
            CubeDim::new_3d(256, 1, 1),
            BufferArg::from_raw_parts(b.clone(), (N) as usize),
            BufferArg::from_raw_parts(r.clone(), (N) as usize),
            N,
        );
        for j in 0..N {
            solve_row::launch_unchecked(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_3d(1, 1, 1),
                BufferArg::from_raw_parts(L.clone(), (N * N) as usize),
                BufferArg::from_raw_parts(r.clone(), (N) as usize),
                BufferArg::from_raw_parts(x.clone(), (N) as usize),
                j,
                N,
            );
            if j + 1 < N {
                eliminate::launch_unchecked(
                    client,
                    CubeCount::Static(((N - j - 1) as u32).div_ceil(256), 1, 1),
                    CubeDim::new_3d(256, 1, 1),
                    BufferArg::from_raw_parts(L.clone(), (N * N) as usize),
                    BufferArg::from_raw_parts(r.clone(), (N) as usize),
                    BufferArg::from_raw_parts(x.clone(), (N) as usize),
                    j,
                    N,
                    N - j - 1,
                );
            }
        }
    }
}
