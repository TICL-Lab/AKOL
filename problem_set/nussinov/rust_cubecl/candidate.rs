#![allow(non_snake_case)]
use cubecl::{client::Client, prelude::*, server::Handle};

// One launch per diagonal, j = i + d.
#[cube(launch_unchecked)]
fn diagonal(seq: &[i32], table: &mut [i32], d: i64, N: i64, complement_sum: i64, bonus: i64, ni: i64) {
    let i = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as i64;
    if i < ni {
        let j: i64 = i + d;
        let pair: i64 = seq[i as usize] as i64 + seq[j as usize] as i64;
        let gain: i32 = select(pair == complement_sum, bonus, 0) as i32;
        let mut best: i32 = table[(i * N + j) as usize].max(table[(i * N + j - 1) as usize]);
        best = best.max(table[((i + 1) * N + j) as usize]);
        best = best.max(table[((i + 1) * N + j - 1) as usize] + gain);
        for m in 1..d {
            best = best.max(table[(i * N + i + m) as usize] + table[((i + m + 1) * N + j) as usize]);
        }
        table[(i * N + j) as usize] = best;
    }
}

pub fn nussinov_fp64(client: &Client, seq: &Handle, table: &Handle, N: i64, complement_sum: i64, pair_bonus: i64) {
    unsafe {
        if 1 < N {
            diagonal::launch_unchecked(
                client,
                CubeCount::Static(((N - 1) as u32).div_ceil(256), 1, 1),
                CubeDim::new_3d(256, 1, 1),
                BufferArg::from_raw_parts(seq.clone(), (N) as usize),
                BufferArg::from_raw_parts(table.clone(), (N * N) as usize),
                1,
                N,
                complement_sum,
                0,
                N - 1,
            );
        }
        for d in 2..N {
            diagonal::launch_unchecked(
                client,
                CubeCount::Static(((N - d) as u32).div_ceil(256), 1, 1),
                CubeDim::new_3d(256, 1, 1),
                BufferArg::from_raw_parts(seq.clone(), (N) as usize),
                BufferArg::from_raw_parts(table.clone(), (N * N) as usize),
                d,
                N,
                complement_sum,
                pair_bonus,
                N - d,
            );
        }
    }
}
