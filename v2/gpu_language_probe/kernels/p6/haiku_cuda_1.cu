// Cloud-in-cell deposition: sort particles by base cell (CUB radix sort),
// gather them into sorted arrays, accumulate runs of equal base cell in
// registers, and flush each run with 8 double atomics.
#include <cstdint>
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>

static int* s_keys = nullptr;
static int* s_vin = nullptr;
static int* s_vout = nullptr;
static double* s_fx = nullptr;
static double* s_fy = nullptr;
static double* s_fz = nullptr;
static double* s_q = nullptr;
static void* s_tmp = nullptr;
static long long s_cap = 0;
static size_t s_tmp_cap = 0;

__global__ void iota_kernel(int* v, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) v[i] = i;
}

__global__ void gather_kernel(const int* perm, const double* fx, const double* fy,
                              const double* fz, const double* q,
                              double* sfx, double* sfy, double* sfz, double* sq, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int p = perm[i];
    sfx[i] = fx[p];
    sfy[i] = fy[p];
    sfz[i] = fz[p];
    sq[i] = q[p];
}

__device__ __forceinline__ void flush_run(int b, const double* acc, double* rho,
                                          int nx, int ny, int nz) {
    int ix = b % nx;
    int r = b / nx;
    int iy = r % ny;
    int iz = r / ny;
    int jx = (ix + 1 == nx) ? 0 : ix + 1;
    int jy = (iy + 1 == ny) ? 0 : iy + 1;
    int jz = (iz + 1 == nz) ? 0 : iz + 1;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        int x = (d & 1) ? jx : ix;
        int y = (d & 2) ? jy : iy;
        int z = (d & 4) ? jz : iz;
        atomicAdd(&rho[x + nx * (y + ny * z)], acc[d]);
    }
}

#define CHUNK 32

__global__ void reduce_kernel(const int* keys, const double* sfx, const double* sfy,
                              const double* sfz, const double* sq, double* rho,
                              int n, int nx, int ny, int nz) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long start = t * CHUNK;
    if (start >= n) return;
    long long end = start + CHUNK;
    if (end > n) end = n;

    int curb = -1;
    double acc[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) acc[d] = 0.0;

    for (long long i = start; i < end; ++i) {
        int b = keys[i];
        if (b != curb) {
            if (curb >= 0) flush_run(curb, acc, rho, nx, ny, nz);
            curb = b;
#pragma unroll
            for (int d = 0; d < 8; ++d) acc[d] = 0.0;
        }
        double x1 = sfx[i], y1 = sfy[i], z1 = sfz[i];
        double qp = sq[i];
        double x0 = 1.0 - x1, y0 = 1.0 - y1, z0 = 1.0 - z1;
        acc[0] += qp * x0 * y0 * z0;
        acc[1] += qp * x1 * y0 * z0;
        acc[2] += qp * x0 * y1 * z0;
        acc[3] += qp * x1 * y1 * z0;
        acc[4] += qp * x0 * y0 * z1;
        acc[5] += qp * x1 * y0 * z1;
        acc[6] += qp * x0 * y1 * z1;
        acc[7] += qp * x1 * y1 * z1;
    }
    if (curb >= 0) flush_run(curb, acc, rho, nx, ny, nz);
}

extern "C" void deposit(const int32_t* cell, const double* fx, const double* fy,
                        const double* fz, const double* q, double* rho,
                        long long npart, long long nx, long long ny, long long nz) {
    const long long ncell = nx * ny * nz;
    const long long n = npart;
    const int threads = 256;

    cudaMemsetAsync(rho, 0, sizeof(double) * (size_t)ncell, 0);
    if (n <= 0) return;

    if (s_cap < n) {
        if (s_keys) cudaFree(s_keys);
        if (s_vin) cudaFree(s_vin);
        if (s_vout) cudaFree(s_vout);
        if (s_fx) cudaFree(s_fx);
        if (s_fy) cudaFree(s_fy);
        if (s_fz) cudaFree(s_fz);
        if (s_q) cudaFree(s_q);
        cudaMalloc(&s_keys, sizeof(int) * n);
        cudaMalloc(&s_vin, sizeof(int) * n);
        cudaMalloc(&s_vout, sizeof(int) * n);
        cudaMalloc(&s_fx, sizeof(double) * n);
        cudaMalloc(&s_fy, sizeof(double) * n);
        cudaMalloc(&s_fz, sizeof(double) * n);
        cudaMalloc(&s_q, sizeof(double) * n);
        s_cap = n;
    }

    int bits = 1;
    while ((1LL << bits) < ncell) bits++;

    size_t tb = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, tb, cell, s_keys, s_vin, s_vout,
                                    (int)n, 0, bits);
    if (s_tmp_cap < tb) {
        if (s_tmp) cudaFree(s_tmp);
        cudaMalloc(&s_tmp, tb);
        s_tmp_cap = tb;
    }

    iota_kernel<<<(int)((n + threads - 1) / threads), threads>>>(s_vin, (int)n);
    cub::DeviceRadixSort::SortPairs(s_tmp, tb, cell, s_keys, s_vin, s_vout,
                                    (int)n, 0, bits);

    gather_kernel<<<(int)((n + threads - 1) / threads), threads>>>(
        s_vout, fx, fy, fz, q, s_fx, s_fy, s_fz, s_q, (int)n);

    long long nthr = (n + CHUNK - 1) / CHUNK;
    int blocks = (int)((nthr + threads - 1) / threads);
    reduce_kernel<<<blocks, threads>>>(s_keys, s_fx, s_fy, s_fz, s_q, rho,
                                       (int)n, (int)nx, (int)ny, (int)nz);
}
