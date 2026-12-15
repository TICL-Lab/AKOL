#![allow(non_snake_case)]
use cubecl::{client::Client, prelude::*, server::Handle};

// One thread per image line, first along j and then along i. Lines start `across` apart, pixels `along` apart.
#[cube(launch_unchecked)]
fn filter_line(src: &[f64], dst: &mut [f64], length: i64, across: i64, along: i64, a1: f64, a2: f64, a3: f64, a4: f64, b1: f64, b2: f64, ni: i64) {
    let i = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as i64;
    if i < ni {
        let mut x1: f64 = 0.0;
        let mut y1: f64 = 0.0;
        let mut y2: f64 = 0.0;
        for p in 0..length {
            let x0: f64 = src[(i * across + p * along) as usize];
            let y0: f64 = a1 * x0 + a2 * x1 + b1 * y1 + b2 * y2;
            dst[(i * across + p * along) as usize] = y0;
            x1 = x0;
            y2 = y1;
            y1 = y0;
        }
        let mut r1: f64 = 0.0;
        let mut r2: f64 = 0.0;
        let mut s1: f64 = 0.0;
        let mut s2: f64 = 0.0;
        for m in 0..length {
            let q: i64 = i * across + (length - 1 - m) * along;
            let s0: f64 = a3 * r1 + a4 * r2 + b1 * s1 + b2 * s2;
            dst[q as usize] = dst[q as usize] + s0;
            r2 = r1;
            r1 = src[q as usize];
            s2 = s1;
            s1 = s0;
        }
    }
}

pub fn deriche_fp64(client: &Client, imgIn: &Handle, imgOut: &Handle, H: i64, W: i64, alpha: f64) {
    unsafe {
        let e = (-alpha).exp();
        let k = (1.0 - e) * (1.0 - e) / (1.0 + 2.0 * alpha * e - (2.0 * alpha).exp());
        let a2 = k * e * (alpha - 1.0);
        let a3 = k * e * (alpha + 1.0);
        let a4 = (-k) * ((-2.0) * alpha).exp();
        let b1 = 2.0f64.powf(-alpha);
        let b2 = -((-2.0) * alpha).exp();
        let t = client.empty((W * H) as usize * 8);
        filter_line::launch_unchecked(
            client,
            CubeCount::Static((W as u32).div_ceil(256), 1, 1),
            CubeDim::new_3d(256, 1, 1),
            BufferArg::from_raw_parts(imgIn.clone(), (W * H) as usize),
            BufferArg::from_raw_parts(t.clone(), (W * H) as usize),
            H,
            H,
            1,
            k,
            a2,
            a3,
            a4,
            b1,
            b2,
            W,
        );
        filter_line::launch_unchecked(
            client,
            CubeCount::Static((H as u32).div_ceil(256), 1, 1),
            CubeDim::new_3d(256, 1, 1),
            BufferArg::from_raw_parts(t.clone(), (W * H) as usize),
            BufferArg::from_raw_parts(imgOut.clone(), (W * H) as usize),
            W,
            1,
            H,
            k,
            a2,
            a3,
            a4,
            b1,
            b2,
            H,
        );
    }
}
