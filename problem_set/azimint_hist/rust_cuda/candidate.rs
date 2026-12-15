#![allow(non_snake_case)]
use cuda_std::prelude::*;

// Split the points into CHUNKS pieces; each thread handles one piece, then the pieces are combined.
#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn chunk_range(radius: *const f64, ends: *mut f64, size: i64, N: i64, nc: i64) {
    let c = (thread::block_idx_x() * thread::block_dim_x() + thread::thread_idx_x()) as i64;
    if c < nc {
        let mut lo: f64 = *radius.add(0);
        let mut hi: f64 = *radius.add(0);
        let first: i64 = c * size;
        let last: i64 = (if first + size < N { first + size } else { N });
        for p in first..last {
            let r: f64 = *radius.add(p as usize);
            lo = (if r < lo { r } else { lo });
            hi = (if r > hi { r } else { hi });
        }
        *ends.add((2 * c) as usize) = lo;
        *ends.add((2 * c + 1) as usize) = hi;
    }
}

#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn full_range(ends: *const f64, limits: *mut f64, CHUNKS: i64) {
    let mut lo: f64 = *ends.add(0);
    let mut hi: f64 = *ends.add(1);
    for c in 1..CHUNKS {
        let a: f64 = *ends.add((2 * c) as usize);
        let b: f64 = *ends.add((2 * c + 1) as usize);
        lo = (if a < lo { a } else { lo });
        hi = (if b > hi { b } else { hi });
    }
    *limits.add(0) = lo;
    *limits.add(1) = hi;
}

#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn chunk_histogram(data: *const f64, radius: *const f64, limits: *const f64, sums: *mut f64, counts: *mut f64, size: i64, N: i64, npt: i64, nc: i64) {
    let c = (thread::block_idx_x() * thread::block_dim_x() + thread::thread_idx_x()) as i64;
    if c < nc {
        let lo: f64 = *limits.add(0);
        let width: f64 = (*limits.add(1) - lo) / npt as f64;
        for b in 0..npt {
            *sums.add((c * npt + b) as usize) = 0.0;
            *counts.add((c * npt + b) as usize) = 0.0;
        }
        let first: i64 = c * size;
        let last: i64 = (if first + size < N { first + size } else { N });
        for p in first..last {
            let r: f64 = *radius.add(p as usize);
            let guess: i64 = ((r - lo) / width) as i64;
            let mut slot: i64 = (if guess < npt - 1 { guess } else { npt - 1 });
            if r < lo + slot as f64 * width {
                slot = slot - 1;
            }
            if slot < npt - 1 {
                if r >= lo + (slot + 1) as f64 * width {
                    slot = slot + 1;
                }
            }
            let q: i64 = c * npt + slot;
            *sums.add(q as usize) = *sums.add(q as usize) + *data.add(p as usize);
            *counts.add(q as usize) = *counts.add(q as usize) + 1.0;
        }
    }
}

#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn combine(sums: *const f64, counts: *const f64, out: *mut f64, CHUNKS: i64, npt: i64, nb: i64) {
    let b = (thread::block_idx_x() * thread::block_dim_x() + thread::thread_idx_x()) as i64;
    if b < nb {
        let mut s: f64 = 0.0;
        let mut n: f64 = 0.0;
        for c in 0..CHUNKS {
            s = s + *sums.add((c * npt + b) as usize);
            n = n + *counts.add((c * npt + b) as usize);
        }
        *out.add(b as usize) = s / n;
    }
}

// The host half: launches the kernels. The file is compiled once for the GPU and once for the host.
#[cfg(not(target_os = "cuda"))]
mod host {
    use cust::prelude::*;

    #[no_mangle]
    pub unsafe extern "C" fn azimint_hist_fp64(data: *const f64, out: *mut f64, radius: *const f64, N: i64, npt: i64, workspace: *mut u8, workspace_size: i64) {
        let _ = (workspace, workspace_size);
        let stream = Stream::new(StreamFlags::DEFAULT, None).unwrap();
        let chunk_range = crate::module().get_function("chunk_range").unwrap();
        let full_range = crate::module().get_function("full_range").unwrap();
        let chunk_histogram = crate::module().get_function("chunk_histogram").unwrap();
        let combine = crate::module().get_function("combine").unwrap();
        let CHUNKS: i64 = 4096;
        let size: i64 = (N + CHUNKS - 1) / CHUNKS;
        let ends = DeviceBuffer::<f64>::uninitialized((2 * CHUNKS) as usize).unwrap();
        let limits = DeviceBuffer::<f64>::uninitialized((2) as usize).unwrap();
        let sums = DeviceBuffer::<f64>::uninitialized((CHUNKS * npt) as usize).unwrap();
        let counts = DeviceBuffer::<f64>::uninitialized((CHUNKS * npt) as usize).unwrap();
        launch!(chunk_range<<<(CHUNKS as u32).div_ceil(256), 256, 0, stream>>>(radius, ends.as_device_ptr(), size, N, CHUNKS)).unwrap();
        launch!(full_range<<<1, 1, 0, stream>>>(ends.as_device_ptr(), limits.as_device_ptr(), CHUNKS)).unwrap();
        launch!(chunk_histogram<<<(CHUNKS as u32).div_ceil(256), 256, 0, stream>>>(data, radius, limits.as_device_ptr(), sums.as_device_ptr(), counts.as_device_ptr(), size, N, npt, CHUNKS)).unwrap();
        launch!(combine<<<(npt as u32).div_ceil(256), 256, 0, stream>>>(sums.as_device_ptr(), counts.as_device_ptr(), out, CHUNKS, npt, npt)).unwrap();
        stream.synchronize().unwrap();
    }
}
