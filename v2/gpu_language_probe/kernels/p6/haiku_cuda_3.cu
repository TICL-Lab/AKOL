// Cloud-in-cell deposition on a periodic mesh.
// Approach: counting sort of particles by base cell (CUB scan), then a
// gather kernel with one thread per mesh cell that sums the contributions
// of the 8 neighbouring base-cell bins. No float64 atomics on rho, and every
// cell is written directly (no separate zeroing needed).
#include <cstdint>
#include <cuda_runtime.h>
#include <cub/cub.cuh>

struct P4 {
    double x, y, z, q;
};

static int*  g_cnt = nullptr;   // ncell+1
static int*  g_off = nullptr;   // ncell+1
static int*  g_cur = nullptr;   // ncell
static P4*   g_sorted = nullptr;
static void* g_tmp = nullptr;
static size_t g_cap_cells = 0;  // capacity in cells (for cnt/off/cur)
static size_t g_cap_part = 0;   // capacity in particles
static size_t g_cap_tmp = 0;    // bytes

__global__ void hist_kernel(const int32_t* __restrict__ cell, int* __restrict__ cnt, int npart) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < npart) atomicAdd(&cnt[cell[p]], 1);
}

__global__ void scatter_kernel(const int32_t* __restrict__ cell,
                               const double* __restrict__ fx, const double* __restrict__ fy,
                               const double* __restrict__ fz, const double* __restrict__ q,
                               int* __restrict__ cur, P4* __restrict__ sorted, int npart) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npart) return;
    int pos = atomicAdd(&cur[cell[p]], 1);
    P4 e;
    e.x = fx[p];
    e.y = fy[p];
    e.z = fz[p];
    e.q = q[p];
    sorted[pos] = e;
}

__global__ void gather_kernel(const int* __restrict__ off, const P4* __restrict__ s,
                              double* __restrict__ rho, int nx, int ny, int nz, int ncell) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncell) return;
    int ix = c % nx;
    int r = c / nx;
    int iy = r % ny;
    int iz = r / ny;
    int ixm = (ix == 0) ? nx - 1 : ix - 1;
    int iym = (iy == 0) ? ny - 1 : iy - 1;
    int izm = (iz == 0) ? nz - 1 : iz - 1;

    double acc = 0.0;
#pragma unroll
    for (int dz = 0; dz < 2; ++dz) {
        int sz = dz ? izm : iz;
#pragma unroll
        for (int dy = 0; dy < 2; ++dy) {
            int sy = dy ? iym : iy;
#pragma unroll
            for (int dx = 0; dx < 2; ++dx) {
                int sx = dx ? ixm : ix;
                int sb = sx + nx * (sy + ny * sz);
                int beg = off[sb];
                int end = off[sb + 1];
                for (int i = beg; i < end; ++i) {
                    P4 e = s[i];
                    double wx = dx ? e.x : 1.0 - e.x;
                    double wy = dy ? e.y : 1.0 - e.y;
                    double wz = dz ? e.z : 1.0 - e.z;
                    acc += e.q * wx * wy * wz;
                }
            }
        }
    }
    rho[c] = acc;
}

extern "C" void deposit(const int32_t* cell, const double* fx, const double* fy, const double* fz,
                        const double* q, double* rho, long long npart, long long nx, long long ny,
                        long long nz) {
    const int threads = 256;
    const int ncell = (int)(nx * ny * nz);
    const int np = (int)npart;

    // Ensure scratch capacity.
    if ((size_t)(ncell + 1) > g_cap_cells) {
        if (g_cnt) cudaFree(g_cnt);
        if (g_off) cudaFree(g_off);
        if (g_cur) cudaFree(g_cur);
        size_t n = (size_t)(ncell + 1);
        cudaMalloc((void**)&g_cnt, n * sizeof(int));
        cudaMalloc((void**)&g_off, n * sizeof(int));
        cudaMalloc((void**)&g_cur, n * sizeof(int));
        g_cap_cells = n;
    }
    if ((size_t)np > g_cap_part) {
        if (g_sorted) cudaFree(g_sorted);
        size_t n = (size_t)(np > 0 ? np : 1);
        cudaMalloc((void**)&g_sorted, n * sizeof(P4));
        g_cap_part = n;
    }
    size_t tmp_bytes = 0;
    cub::DeviceScan::ExclusiveSum(nullptr, tmp_bytes, g_cnt, g_off, ncell + 1);
    if (tmp_bytes > g_cap_tmp) {
        if (g_tmp) cudaFree(g_tmp);
        cudaMalloc(&g_tmp, tmp_bytes);
        g_cap_tmp = tmp_bytes;
    }

    // 1. Histogram of base cells.
    cudaMemsetAsync(g_cnt, 0, (size_t)(ncell + 1) * sizeof(int));
    if (np > 0)
        hist_kernel<<<(np + threads - 1) / threads, threads>>>(cell, g_cnt, np);

    // 2. Exclusive scan -> offsets (off[ncell] == npart).
    cub::DeviceScan::ExclusiveSum(g_tmp, g_cap_tmp, g_cnt, g_off, ncell + 1);

    // 3. Scatter particles into sorted order.
    cudaMemcpyAsync(g_cur, g_off, (size_t)ncell * sizeof(int), cudaMemcpyDeviceToDevice);
    if (np > 0)
        scatter_kernel<<<(np + threads - 1) / threads, threads>>>(cell, fx, fy, fz, q, g_cur,
                                                                  g_sorted, np);

    // 4. Gather per mesh cell (writes every cell).
    gather_kernel<<<(ncell + threads - 1) / threads, threads>>>(g_off, g_sorted, rho,
                                                                (int)nx, (int)ny, (int)nz, ncell);
}
