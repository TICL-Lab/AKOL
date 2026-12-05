// Cloud-in-cell charge deposition on a periodic 3D mesh.
// Each warp combines lanes that hit the same mesh cell (__match_any_sync),
// sums their contributions with shuffles, and issues one float64 atomicAdd
// per distinct cell per corner. This removes most atomic contention when
// many particles share cells, and falls back to a plain atomic otherwise.
#include <cstdint>
#include <cuda_runtime.h>

__global__ void deposit_warp(const int32_t* __restrict__ cell,
                             const double* __restrict__ fx,
                             const double* __restrict__ fy,
                             const double* __restrict__ fz,
                             const double* __restrict__ q,
                             double* __restrict__ rho,
                             int npart, int nx, int ny, int nz) {
    const unsigned FULL = 0xffffffffu;
    int lane = threadIdx.x & 31;
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int pe = p < npart ? p : (npart - 1);
    bool valid = p < npart;

    int c = cell[pe];
    int ix = c % nx;
    int r = c / nx;
    int iy = r % ny;
    int iz = r / ny;
    int jx = (ix + 1 == nx) ? 0 : ix + 1;
    int jy = (iy + 1 == ny) ? 0 : iy + 1;
    int jz = (iz + 1 == nz) ? 0 : iz + 1;

    double wx1 = fx[pe], wy1 = fy[pe], wz1 = fz[pe];
    double wx0 = 1.0 - wx1, wy0 = 1.0 - wy1, wz0 = 1.0 - wz1;
    double qp = valid ? q[pe] : 0.0;

    int a[8];
    double v[8];
    a[0] = ix + nx * (iy + ny * iz);
    a[1] = jx + nx * (iy + ny * iz);
    a[2] = ix + nx * (jy + ny * iz);
    a[3] = jx + nx * (jy + ny * iz);
    a[4] = ix + nx * (iy + ny * jz);
    a[5] = jx + nx * (iy + ny * jz);
    a[6] = ix + nx * (jy + ny * jz);
    a[7] = jx + nx * (jy + ny * jz);
    v[0] = qp * wx0 * wy0 * wz0;
    v[1] = qp * wx1 * wy0 * wz0;
    v[2] = qp * wx0 * wy1 * wz0;
    v[3] = qp * wx1 * wy1 * wz0;
    v[4] = qp * wx0 * wy0 * wz1;
    v[5] = qp * wx1 * wy0 * wz1;
    v[6] = qp * wx0 * wy1 * wz1;
    v[7] = qp * wx1 * wy1 * wz1;

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int addr = a[k];
        double val = v[k];
        unsigned m = __match_any_sync(FULL, addr);
        int leader = __ffs((int)m) - 1;
        if (__any_sync(FULL, __popc(m) > 1)) {
            double s = 0.0;
            for (int i = 0; i < 32; ++i) {
                double w = __shfl_sync(FULL, val, i);
                if ((m >> i) & 1u) s += w;
            }
            val = s;
        }
        if (lane == leader) atomicAdd(&rho[addr], val);
    }
}

extern "C" void deposit(const int32_t* cell, const double* fx, const double* fy, const double* fz,
                        const double* q, double* rho, long long npart, long long nx, long long ny,
                        long long nz) {
    const long long ncell = nx * ny * nz;
    cudaMemsetAsync(rho, 0, (size_t)ncell * sizeof(double), 0);
    if (npart > 0) {
        const int threads = 256;
        int blocks = (int)((npart + threads - 1) / threads);
        deposit_warp<<<blocks, threads>>>(cell, fx, fy, fz, q, rho,
                                          (int)npart, (int)nx, (int)ny, (int)nz);
    }
}
