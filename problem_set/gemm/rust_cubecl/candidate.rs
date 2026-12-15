use cubecl::{client::Client, prelude::*, server::Handle};

/// One unit per element of C.
#[cube(launch_unchecked)]
fn gemm_kernel(a: &[f64], b: &[f64], c: &mut [f64], ni: u32, nj: u32, nk: u32, alpha: f64, beta: f64) {
    let i = CUBE_POS_Y * CUBE_DIM_Y + UNIT_POS_Y;
    let j = CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X;
    if i < ni && j < nj {
        let (i, j, nj, nk) = (i as usize, j as usize, nj as usize, nk as usize);
        let mut s = 0.0f64;
        for k in 0..nk {
            s += a[i * nk + k] * b[k * nj + j];
        }
        c[i * nj + j] = beta * c[i * nj + j] + alpha * s;
    }
}

#[allow(non_snake_case)]
pub fn gemm_fp64(client: &Client, A: &Handle, B: &Handle, C: &Handle, NI: i64, NJ: i64, NK: i64, alpha: f64, beta: f64) {
    unsafe {
        gemm_kernel::launch_unchecked(
            client,
            CubeCount::Static((NJ as u32).div_ceil(16), (NI as u32).div_ceil(16), 1),
            CubeDim::new_3d(16, 16, 1),
            BufferArg::from_raw_parts(A.clone(), (NI * NK) as usize),
            BufferArg::from_raw_parts(B.clone(), (NK * NJ) as usize),
            BufferArg::from_raw_parts(C.clone(), (NI * NJ) as usize),
            NI as u32,
            NJ as u32,
            NK as u32,
            alpha,
            beta,
        );
    }
}
