#![allow(non_snake_case)]
use cubecl::{client::Client, prelude::*, server::Handle};

// Split the points into CHUNKS pieces; each thread handles one piece, then the pieces are combined.
#[cube(launch_unchecked)]
fn chunk_range(radius: &[f64], ends: &mut [f64], size: i64, N: i64, nc: i64) {
    let c = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as i64;
    if c < nc {
        let mut lo: f64 = radius[0];
        let mut hi: f64 = radius[0];
        let first: i64 = c * size;
        let last: i64 = select(first + size < N, first + size, N);
        for p in first..last {
            let r: f64 = radius[p as usize];
            lo = select(r < lo, r, lo);
            hi = select(r > hi, r, hi);
        }
        ends[(2 * c) as usize] = lo;
        ends[(2 * c + 1) as usize] = hi;
    }
}

#[cube(launch_unchecked)]
fn full_range(ends: &[f64], limits: &mut [f64], CHUNKS: i64) {
    let mut lo: f64 = ends[0];
    let mut hi: f64 = ends[1];
    for c in 1..CHUNKS {
        let a: f64 = ends[(2 * c) as usize];
        let b: f64 = ends[(2 * c + 1) as usize];
        lo = select(a < lo, a, lo);
        hi = select(b > hi, b, hi);
    }
    limits[0] = lo;
    limits[1] = hi;
}

#[cube(launch_unchecked)]
fn chunk_histogram(data: &[f64], radius: &[f64], limits: &[f64], sums: &mut [f64], counts: &mut [f64], size: i64, N: i64, npt: i64, nc: i64) {
    let c = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as i64;
    if c < nc {
        let lo: f64 = limits[0];
        let width: f64 = (limits[1] - lo) / npt as f64;
        for b in 0..npt {
            sums[(c * npt + b) as usize] = 0.0;
            counts[(c * npt + b) as usize] = 0.0;
        }
        let first: i64 = c * size;
        let last: i64 = select(first + size < N, first + size, N);
        for p in first..last {
            let r: f64 = radius[p as usize];
            let guess: i64 = ((r - lo) / width) as i64;
            let mut slot: i64 = select(guess < npt - 1, guess, npt - 1);
            if r < lo + slot as f64 * width {
                slot = slot - 1;
            }
            if slot < npt - 1 {
                if r >= lo + (slot + 1) as f64 * width {
                    slot = slot + 1;
                }
            }
            let q: i64 = c * npt + slot;
            sums[q as usize] = sums[q as usize] + data[p as usize];
            counts[q as usize] = counts[q as usize] + 1.0;
        }
    }
}

#[cube(launch_unchecked)]
fn combine(sums: &[f64], counts: &[f64], out: &mut [f64], CHUNKS: i64, npt: i64, nb: i64) {
    let b = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as i64;
    if b < nb {
        let mut s: f64 = 0.0;
        let mut n: f64 = 0.0;
        for c in 0..CHUNKS {
            s = s + sums[(c * npt + b) as usize];
            n = n + counts[(c * npt + b) as usize];
        }
        out[b as usize] = s / n;
    }
}

pub fn azimint_hist_fp64(client: &Client, data: &Handle, out: &Handle, radius: &Handle, N: i64, npt: i64) {
    unsafe {
        let CHUNKS: i64 = 4096;
        let size: i64 = (N + CHUNKS - 1) / CHUNKS;
        let ends = client.empty((2 * CHUNKS) as usize * 8);
        let limits = client.empty((2) as usize * 8);
        let sums = client.empty((CHUNKS * npt) as usize * 8);
        let counts = client.empty((CHUNKS * npt) as usize * 8);
        chunk_range::launch_unchecked(
            client,
            CubeCount::Static((CHUNKS as u32).div_ceil(256), 1, 1),
            CubeDim::new_3d(256, 1, 1),
            BufferArg::from_raw_parts(radius.clone(), (N) as usize),
            BufferArg::from_raw_parts(ends.clone(), (2 * CHUNKS) as usize),
            size,
            N,
            CHUNKS,
        );
        full_range::launch_unchecked(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_3d(1, 1, 1),
            BufferArg::from_raw_parts(ends.clone(), (2 * CHUNKS) as usize),
            BufferArg::from_raw_parts(limits.clone(), (2) as usize),
            CHUNKS,
        );
        chunk_histogram::launch_unchecked(
            client,
            CubeCount::Static((CHUNKS as u32).div_ceil(256), 1, 1),
            CubeDim::new_3d(256, 1, 1),
            BufferArg::from_raw_parts(data.clone(), (N) as usize),
            BufferArg::from_raw_parts(radius.clone(), (N) as usize),
            BufferArg::from_raw_parts(limits.clone(), (2) as usize),
            BufferArg::from_raw_parts(sums.clone(), (CHUNKS * npt) as usize),
            BufferArg::from_raw_parts(counts.clone(), (CHUNKS * npt) as usize),
            size,
            N,
            npt,
            CHUNKS,
        );
        combine::launch_unchecked(
            client,
            CubeCount::Static((npt as u32).div_ceil(256), 1, 1),
            CubeDim::new_3d(256, 1, 1),
            BufferArg::from_raw_parts(sums.clone(), (CHUNKS * npt) as usize),
            BufferArg::from_raw_parts(counts.clone(), (CHUNKS * npt) as usize),
            BufferArg::from_raw_parts(out.clone(), (npt) as usize),
            CHUNKS,
            npt,
            npt,
        );
    }
}
