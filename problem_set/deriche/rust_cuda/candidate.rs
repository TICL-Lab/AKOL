#![allow(non_snake_case)]
use cuda_std::prelude::*;

// One thread per image line, first along j and then along i. Lines start `across` apart, pixels `along` apart.
#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn filter_line(src: *const f64, dst: *mut f64, length: i64, across: i64, along: i64, a1: f64, a2: f64, a3: f64, a4: f64, b1: f64, b2: f64, ni: i64) {
    let i = (thread::block_idx_x() * thread::block_dim_x() + thread::thread_idx_x()) as i64;
    if i < ni {
        let mut x1: f64 = 0.0;
        let mut y1: f64 = 0.0;
        let mut y2: f64 = 0.0;
        for p in 0..length {
            let x0: f64 = *src.add((i * across + p * along) as usize);
            let y0: f64 = a1 * x0 + a2 * x1 + b1 * y1 + b2 * y2;
            *dst.add((i * across + p * along) as usize) = y0;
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
            *dst.add(q as usize) = *dst.add(q as usize) + s0;
            r2 = r1;
            r1 = *src.add(q as usize);
            s2 = s1;
            s1 = s0;
        }
    }
}

// The host half: launches the kernels. The file is compiled once for the GPU and once for the host.
#[cfg(not(target_os = "cuda"))]
mod host {
    use cust::prelude::*;

    #[no_mangle]
    pub unsafe extern "C" fn deriche_fp64(imgIn: *const f64, imgOut: *mut f64, H: i64, W: i64, alpha: f64, workspace: *mut u8, workspace_size: i64) {
        let _ = (workspace, workspace_size);
        let stream = Stream::new(StreamFlags::DEFAULT, None).unwrap();
        let filter_line = crate::module().get_function("filter_line").unwrap();
        let e = (-alpha).exp();
        let k = (1.0 - e) * (1.0 - e) / (1.0 + 2.0 * alpha * e - (2.0 * alpha).exp());
        let a2 = k * e * (alpha - 1.0);
        let a3 = k * e * (alpha + 1.0);
        let a4 = (-k) * ((-2.0) * alpha).exp();
        let b1 = 2.0f64.powf(-alpha);
        let b2 = -((-2.0) * alpha).exp();
        let t = DeviceBuffer::<f64>::uninitialized((W * H) as usize).unwrap();
        launch!(filter_line<<<(W as u32).div_ceil(256), 256, 0, stream>>>(imgIn, t.as_device_ptr(), H, H, 1i64, k, a2, a3, a4, b1, b2, W)).unwrap();
        launch!(filter_line<<<(H as u32).div_ceil(256), 256, 0, stream>>>(t.as_device_ptr(), imgOut, W, 1i64, H, k, a2, a3, a4, b1, b2, H)).unwrap();
        stream.synchronize().unwrap();
    }
}
