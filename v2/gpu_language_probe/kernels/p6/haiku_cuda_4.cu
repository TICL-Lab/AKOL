// Cloud-in-cell deposition on a periodic 3D mesh.
// Approach: counting sort of particles by base cell (int atomics + CUB scan),
// then one thread per mesh cell gathers the contributions of the 8 neighbouring
// base cells from the sorted array. No float64 atomics, every cell written once.
#include <cstdint>
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>

__global__ void hist_kernel(const int32_t* __restrict__ cell, int* __restrict__ cnt, int np) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < np) atomicAdd(&cnt[cell[p]], 1);
}

__global__ void scatter_kernel(const int32_t* __restrict__ cell,
                               const double* __restrict__ fx,
                               const double* __restrict__ fy,
                               const double* __restrict__ fz,
                               const double* __restrict__ q,
                               const int* __restrict__ start,
                               int* __restrict__ cur,
                               double4* __restrict__ sp, int np) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= np) return;
    int c = cell[p];
    int pos = start[c] + atomicAdd(&cur[c], 1);
    sp[pos] = make_double4(fx[p], fy[p], fz[p], q[p]);
}

__global__ void gather_kernel(const int* __restrict__ start, const double4* __restrict__ sp,
                              double* __restrict__ rho, int nx, int ny, int nz, int ncell) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= ncell) return;
    int ix = m % nx;
    int r = m / nx;
    int iy = r % ny;
    int iz = r / ny;
    double acc = 0.0;
    for (int dz = 0; dz < 2; ++dz) {
        int bz = dz ? (iz - 1 + nz) % nz : iz;
        for (int dy = 0; dy < 2; ++dy) {
            int by = dy ? (iy - 1 + ny) % ny : iy;
            for (int dx = 0; dx < 2; ++dx) {
                int bx = dx ? (ix - 1 + nx) % nx : ix;
                int b = bx + nx * (by + ny * bz);
                int s = start[b];
                int e = start[b + 1];
                for (int p = s; p < e; ++p) {
                    double4 v = sp[p];
                    double wx = dx ? v.x : (1.0 - v.x);
                    double wy = dy ? v.y : (1.0 - v.y);
                    double wz = dz ? v.z : (1.0 - v.z);
                    acc += v.w * wx * wy * wz;
                }
            }
        }
    }
    rho[m] = acc;
}

static int* g_cnt = nullptr;
static int* g_start = nullptr;
static size_t g_cap_cells = 0;
static double4* g_sorted = nullptr;
static size_t g_cap_part = 0;
static void* g_tmp = nullptr;
static size_t g_tmp_cap = 0;

extern "C" void deposit(const int32_t* cell, const double* fx, const double* fy, const double* fz,
                        const double* q, double* rho, long long npart, long long nx, long long ny,
                        long long nz) {
    const int threads = 256;
    const int ncell = (int)(nx * ny * nz);
    const int np = (int)npart;
    const size_t need = (size_t)ncell + 1;

    if (need > g_cap_cells) {
        if (g_cnt) cudaFree(g_cnt);
        if (g_start) cudaFree(g_start);
        cudaMalloc(&g_cnt, need * sizeof(int));
        cudaMalloc(&g_start, need * sizeof(int));
        g_cap_cells = need;
    }
    if ((size_t)np > g_cap_part) {
        if (g_sorted) cudaFree(g_sorted);
        cudaMalloc(&g_sorted, (size_t)np * sizeof(double4));
        g_cap_part = (size_t)np;
    }
    size_t tb = 0;
    cub::DeviceScan::ExclusiveSum(nullptr, tb, g_cnt, g_start, need);
    if (tb > g_tmp_cap) {
        if (g_tmp) cudaFree(g_tmp);
        cudaMalloc(&g_tmp, tb);
        g_tmp_cap = tb;
    }

    cudaMemsetAsync(g_cnt, 0, need * sizeof(int));
    if (np > 0)
        hist_kernel<<<(np + threads - 1) / threads, threads>>>(cell, g_cnt, np);

    cub::DeviceScan::ExclusiveSum(g_tmp, tb, g_cnt, g_start, need);

    cudaMemsetAsync(g_cnt, 0, need * sizeof(int));
    if (np > 0)
        scatter_kernel<<<(np + threads - 1) / threads, threads>>>(cell, fx, fy, fz, q, g_start,
                                                                   g_cnt, g_sorted, np);

    gather_kernel<<<(ncell + threads - 1) / threads, threads>>>(g_start, g_sorted, rho,
                                                                (int)nx, (int)ny, (int)nz, ncell);
}
