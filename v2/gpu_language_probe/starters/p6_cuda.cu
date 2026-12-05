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
