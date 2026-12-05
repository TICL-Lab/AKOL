// CIC charge deposition on a periodic 3D mesh (float64).
// Zeroing via cudaMemsetAsync; one grid-stride pass over particles, each
// adding q*wx*wy*wz to the eight periodic neighbour cells with float64 atomicAdd.
#include <cstdint>
#include <cuda_runtime.h>

__global__ void deposit_particles(const int32_t* __restrict__ cell,
                                  const double* __restrict__ fx,
                                  const double* __restrict__ fy,
                                  const double* __restrict__ fz,
                                  const double* __restrict__ q,
                                  double* __restrict__ rho,
                                  int npart, int nx, int ny, int nz) {
    int stride = gridDim.x * blockDim.x;
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < npart; p += stride) {
        int c = __ldg(&cell[p]);
        int ix = c % nx;
        int r = c / nx;
        int iy = r % ny;
        int iz = r / ny;
        int jx = (ix + 1 == nx) ? 0 : ix + 1;
        int jy = (iy + 1 == ny) ? 0 : iy + 1;
        int jz = (iz + 1 == nz) ? 0 : iz + 1;

        double wx1 = __ldg(&fx[p]), wy1 = __ldg(&fy[p]), wz1 = __ldg(&fz[p]);
        double wx0 = 1.0 - wx1, wy0 = 1.0 - wy1, wz0 = 1.0 - wz1;
        double qp = __ldg(&q[p]);

        int nxy = nx * ny;
        int b00 = ix + nx * iy;        // (iy)*nx + ix within plane
        int b10 = jx + nx * iy;
        int b01 = ix + nx * jy;
        int b11 = jx + nx * jy;
        int z0 = iz * nxy;
        int z1 = jz * nxy;

        atomicAdd(&rho[b00 + z0], qp * wx0 * wy0 * wz0);
        atomicAdd(&rho[b10 + z0], qp * wx1 * wy0 * wz0);
        atomicAdd(&rho[b01 + z0], qp * wx0 * wy1 * wz0);
        atomicAdd(&rho[b11 + z0], qp * wx1 * wy1 * wz0);
        atomicAdd(&rho[b00 + z1], qp * wx0 * wy0 * wz1);
        atomicAdd(&rho[b10 + z1], qp * wx1 * wy0 * wz1);
        atomicAdd(&rho[b01 + z1], qp * wx0 * wy1 * wz1);
        atomicAdd(&rho[b11 + z1], qp * wx1 * wy1 * wz1);
    }
}

extern "C" void deposit(const int32_t* cell, const double* fx, const double* fy, const double* fz,
                        const double* q, double* rho, long long npart, long long nx, long long ny,
                        long long nz) {
    const int threads = 256;
    const long long ncell = nx * ny * nz;
    cudaMemsetAsync(rho, 0, (size_t)ncell * sizeof(double), 0);
    if (npart > 0) {
        long long blocks = (npart + threads - 1) / threads;
        if (blocks > 65535LL * 16) blocks = 65535LL * 16;
        deposit_particles<<<(unsigned)blocks, threads, 0, 0>>>(
            cell, fx, fy, fz, q, rho, (int)npart, (int)nx, (int)ny, (int)nz);
    }
}
