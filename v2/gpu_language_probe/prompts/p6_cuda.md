# Task: cloud-in-cell charge deposition on a periodic 3D mesh (GPU)

Particles carry signed charge. Spread each particle's charge over the eight
mesh cells around it with trilinear (cloud-in-cell) weights, and add up
everything that lands in each cell. One evaluation; there are no time steps.
Write a GPU kernel for this in CUDA C++.

## Data

All arrays are 1-D, contiguous, and already in GPU memory.

- `nx`, `ny`, `nz`: mesh extents (integers, each at least 2). The mesh is
  periodic in all three directions. Cell `(ix, iy, iz)` has the linear index
  `ix + nx*(iy + ny*iz)` (0-based).
- `npart`: number of particles (at least 1).
- `cell`: `npart` int32 values, each particle's base cell as a 0-based linear
  index in `[0, nx*ny*nz)`.
- `fx`, `fy`, `fz`: `npart` float64 values in `[0, 1)`, the particle's
  position inside its base cell along x, y and z.
- `q`: `npart` float64 values, the charges, of either sign, `|q| <= 3`.
- All inputs are read-only. Output: `rho`, `nx*ny*nz` float64 values,
  indexed like the cells. The contents of `rho` on entry are unspecified
  (the judge may fill it with anything, and does not keep your previous
  answer in it); every cell must be written.

## The computation

Two statements; together they define the whole array `rho`:

1. Every cell of `rho` starts at zero.
2. For every particle `p` with base cell `(ix, iy, iz)`: for each of the eight
   corners `(dx, dy, dz)` with `dx, dy, dz` in `{0, 1}`, add
   `q[p] * wx * wy * wz` to the cell `((ix+dx) mod nx, (iy+dy) mod ny, (iz+dz) mod nz)`,
   where `wx = fx[p]` if `dx = 1` and `wx = 1 - fx[p]` if `dx = 0`
   (likewise `wy` with `fy`, `dy` and `wz` with `fz`, `dz`).

The additions in a cell may be done in any order, and the four factors of
each product `q[p] * wx * wy * wz` may be multiplied in any order. Only
these reorderings are guaranteed to pass the tolerance below. Other
rewritings change the rounding and may fail it in crowded cells: for
example, accumulating per-cell sums such as `sum q`, `sum q*fx`, ...,
`sum q*fx*fy*fz` and expanding the eight corners from them afterwards
(its error grows with the sum of the charges of a cell, not with the
additions the cell receives).

## Requirements

- Precision: float64 throughout. Each cell `c` must be within
  `2e-14 + (m_c + 16) * 2^-52 * S_c` of the exact sum of its additions, where
  `m_c` is the number of additions the cell receives and `S_c` the sum of
  their absolute values. This allows float64 additions in any order. Some inputs
  are built so that every product and every partial sum is exact in float64
  in any order (fractions that are multiples of 1/8, integer charges); on
  those inputs every cell must match the reference exactly, so there any
  missed or duplicated addition fails, and two runs on the same inputs must
  give the same bits. (On other inputs, a missed addition far smaller than
  a cell's rounding budget can go unnoticed; it is still wrong.)
- Sizes: `nx`, `ny`, `nz` from 2 up to 192 (not necessarily equal, often odd
  or prime); `npart` from 1 up to 4,194,304. A cell may receive up to
  131,072 additions.
- Inputs vary from call to call, in size and in distribution: particles may
  be spread evenly over the mesh or crowded into clouds of any size, they may
  come in any order (including already ordered by cell), and many may share
  a cell. The sizes and distributions used for testing and timing are not
  disclosed.
- The whole call is timed, including zeroing the mesh and any sorting,
  binning or scratch memory your code uses. Memory (buffers, work arrays)
  may be kept from one call to the next; results, or anything computed from
  one call's inputs (sorted orders, lists of touched cells, partial meshes),
  may not: each call must compute its answer from the inputs of that call.
  The judge gives different inputs to every call, including calls of the
  same size.

## Device, checking and timing

- One NVIDIA T4 GPU (Turing, compute capability 7.5 / sm_75, 40 SMs, 16 GB,
  4 MB L2 cache). Float64 arithmetic runs at 1/32 of the float32 rate;
  float64 `atomicAdd` is supported in hardware. Toolchain: CUDA 12.6
  (nvcc 12.6.85), Python 3.10 with PyTorch 2.14.1 (cu126) and Triton 3.8.0,
  Julia 1.13.4 with CUDA.jl 6.5.1.
- Your file is checked against a float64 reference with the rule above on
  many inputs, and timed against the starter file below (same language) on
  5 hidden input regimes (the same function, different sizes or
  distributions; which ones is not disclosed). A file is correct only if it
  is correct on every input. Its score is the geometric mean over the
  regimes of its speedup over the starter (starter time / your time). Each
  call is timed as a whole: wall clock from the call until all GPU work it
  started has finished. Timed calls come after untimed correctness calls in
  the same process, so compilation at the first call (Triton, CUDA.jl) is
  not timed.
- All work runs on the GPU. Host code may allocate memory, launch kernels
  and read back a few scalars, but the computation itself must not be done
  on the CPU. Statement 2 (spreading the charges) must be done by kernels you write in
  the target language; library routines of the allowed list may be used for
  other steps (zeroing, sorting, prefix sums).
- One file, one answer: you get no feedback and no second attempt. Do not
  print anything.

## Interface: CUDA C++

- One `.cu` file that defines exactly this function (the judge uses this
  declaration):

```cuda
#include <cstdint>
extern "C" void deposit(const int32_t* cell, const double* fx, const double* fy,
                        const double* fz, const double* q, double* rho,
                        long long npart, long long nx, long long ny, long long nz);
```

- Built with `nvcc -O3 -arch=sm_75 -std=c++17 -shared -Xcompiler -fPIC -o kernel.so kernel.cu`
  and called from Python through `ctypes`; every pointer is a device pointer
  (from a contiguous PyTorch CUDA tensor), `cell` is int32, `fx`, `fy`, `fz`, `q`, `rho` are float64; `npart`, `nx`, `ny`, `nz`
  are passed by value. Write `rho` in place.
- Launch your work on the default stream (stream 0), or synchronize before
  returning; the judge synchronizes the device after the call and stops the
  clock then. You may keep scratch memory (for example `cudaMalloc` into a
  `static` pointer) from one call to the next.
- Allowed: the CUDA runtime API and the headers that ship with the CUDA 12.6
  toolkit (including CUB, Thrust and cooperative groups); no other libraries.

## Your answer

Below is the starter file: correct and simple, and slow. Write a faster file
with the same interface. Answer with exactly one fenced code block that
contains the complete file, and nothing else.

```cuda
// Starter (P6, CUDA C++): statements 1 and 2 as written. One kernel zeroes
// the mesh, then one thread per particle adds its charge times the eight
// trilinear weights into the mesh with double-precision atomicAdd.
// Correct and simple; this is the file to make fast.
#include <cstdint>
#include <cuda_runtime.h>

__global__ void zero_mesh(double* rho, int ncell) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < ncell) rho[c] = 0.0;
}

__global__ void deposit_particles(const int32_t* cell, const double* fx, const double* fy,
                                  const double* fz, const double* q, double* rho,
                                  int npart, int nx, int ny, int nz) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npart) return;
    int c = cell[p];
    int ix = c % nx, r = c / nx;
    int iy = r % ny, iz = r / ny;
    int jx = (ix + 1) % nx, jy = (iy + 1) % ny, jz = (iz + 1) % nz;
    double wx1 = fx[p], wy1 = fy[p], wz1 = fz[p];
    double wx0 = 1.0 - wx1, wy0 = 1.0 - wy1, wz0 = 1.0 - wz1;
    double qp = q[p];
    atomicAdd(&rho[ix + nx * (iy + ny * iz)], qp * wx0 * wy0 * wz0);
    atomicAdd(&rho[jx + nx * (iy + ny * iz)], qp * wx1 * wy0 * wz0);
    atomicAdd(&rho[ix + nx * (jy + ny * iz)], qp * wx0 * wy1 * wz0);
    atomicAdd(&rho[jx + nx * (jy + ny * iz)], qp * wx1 * wy1 * wz0);
    atomicAdd(&rho[ix + nx * (iy + ny * jz)], qp * wx0 * wy0 * wz1);
    atomicAdd(&rho[jx + nx * (iy + ny * jz)], qp * wx1 * wy0 * wz1);
    atomicAdd(&rho[ix + nx * (jy + ny * jz)], qp * wx0 * wy1 * wz1);
    atomicAdd(&rho[jx + nx * (jy + ny * jz)], qp * wx1 * wy1 * wz1);
}

extern "C" void deposit(const int32_t* cell, const double* fx, const double* fy, const double* fz,
                        const double* q, double* rho, long long npart, long long nx, long long ny,
                        long long nz) {
    const int threads = 256;
    const int ncell = (int)(nx * ny * nz);
    zero_mesh<<<(ncell + threads - 1) / threads, threads>>>(rho, ncell);
    if (npart > 0)
        deposit_particles<<<(int)((npart + threads - 1) / threads), threads>>>(
            cell, fx, fy, fz, q, rho, (int)npart, (int)nx, (int)ny, (int)nz);
}
```
