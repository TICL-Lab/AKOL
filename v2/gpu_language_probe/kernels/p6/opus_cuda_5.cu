#include <cstdint>
#include <cuda_runtime.h>

#define FULLMASK 0xffffffffu

__global__ void __launch_bounds__(256)
deposit_particles(const int32_t* __restrict__ cell, const double* __restrict__ fx,
                  const double* __restrict__ fy, const double* __restrict__ fz,
                  const double* __restrict__ q, double* __restrict__ rho,
                  int npart, int nx, int ny, int nz) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    int c = -1;
    double v[8];
#pragma unroll
    for (int k = 0; k < 8; k++) v[k] = 0.0;
    int idx[8];
#pragma unroll
    for (int k = 0; k < 8; k++) idx[k] = 0;

    if (p < npart) {
        c = __ldg(cell + p);
        double wx1 = __ldg(fx + p), wy1 = __ldg(fy + p), wz1 = __ldg(fz + p);
        double qp = __ldg(q + p);
        double wx0 = 1.0 - wx1, wy0 = 1.0 - wy1, wz0 = 1.0 - wz1;
        int ix = c % nx, r = c / nx;
        int iy = r % ny, iz = r / ny;
        int jx = (ix + 1 == nx) ? 0 : ix + 1;
        int jy = (iy + 1 == ny) ? 0 : iy + 1;
        int jz = (iz + 1 == nz) ? 0 : iz + 1;
        int r00 = nx * (iy + ny * iz);
        int r10 = nx * (jy + ny * iz);
        int r01 = nx * (iy + ny * jz);
        int r11 = nx * (jy + ny * jz);
        idx[0] = ix + r00; idx[1] = jx + r00;
        idx[2] = ix + r10; idx[3] = jx + r10;
        idx[4] = ix + r01; idx[5] = jx + r01;
        idx[6] = ix + r11; idx[7] = jx + r11;
        double a0 = qp * wz0, a1 = qp * wz1;
        double b00 = a0 * wy0, b10 = a0 * wy1, b01 = a1 * wy0, b11 = a1 * wy1;
        v[0] = b00 * wx0; v[1] = b00 * wx1;
        v[2] = b10 * wx0; v[3] = b10 * wx1;
        v[4] = b01 * wx0; v[5] = b01 * wx1;
        v[6] = b11 * wx0; v[7] = b11 * wx1;
    }

    unsigned peers = __match_any_sync(FULLMASK, c);
    bool dup = __any_sync(FULLMASK, peers != (1u << lane));
    int first = __ffs(peers) - 1;
    if (dup) {
        int rel_pos = __popc(peers & ((1u << lane) - 1u));
        unsigned pr = peers & (0xfffffffeu << lane);
        while (__any_sync(FULLMASK, pr != 0u)) {
            int next = __ffs(pr);
            int src = next ? next - 1 : lane;
            bool take = (next != 0) && ((rel_pos & 1) == 0);
#pragma unroll
            for (int k = 0; k < 8; k++) {
                double t = __shfl_sync(FULLMASK, v[k], src);
                if (take) v[k] += t;
            }
            int done = rel_pos & 1;
            pr &= ~__ballot_sync(FULLMASK, done);
            rel_pos >>= 1;
        }
    }
    if (c >= 0 && lane == first) {
#pragma unroll
        for (int k = 0; k < 8; k++) atomicAdd(&rho[idx[k]], v[k]);
    }
}

extern "C" void deposit(const int32_t* cell, const double* fx, const double* fy, const double* fz,
                        const double* q, double* rho, long long npart, long long nx, long long ny,
                        long long nz) {
    const int threads = 256;
    const long long ncell = nx * ny * nz;
    cudaMemsetAsync(rho, 0, (size_t)ncell * sizeof(double), 0);
    if (npart > 0) {
        int blocks = (int)((npart + threads - 1) / threads);
        deposit_particles<<<blocks, threads, 0, 0>>>(cell, fx, fy, fz, q, rho, (int)npart,
                                                     (int)nx, (int)ny, (int)nz);
    }
}
