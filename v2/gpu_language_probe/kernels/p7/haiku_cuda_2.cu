// Persistent sync-free sptrsv over all R steps.
// Work items (k, i) with item = k*n + i are grabbed in increasing order by warps.
// Every dependency of an item has a smaller index, so waiting never deadlocks.
// flags[i] = number of steps (0..) for which row i is final.
#include <cstdint>
#include <cuda_runtime.h>

static int* g_flags = nullptr;
static long long g_cap = 0;
static double* g_X = nullptr;
static long long g_xcap = 0;
static unsigned long long* g_ctr = nullptr;

__device__ __forceinline__ int ld_flag(const int* p) {
    return *(volatile const int*)p;
}

__global__ void sptrsv_persist(const int64_t* __restrict__ row_ptr,
                               const int32_t* __restrict__ col_idx,
                               const double* __restrict__ val,
                               const double* __restrict__ b,
                               const double* __restrict__ z,
                               double* __restrict__ x,
                               double* __restrict__ xs,
                               double* __restrict__ X,
                               int* __restrict__ flags,
                               unsigned long long* ctr,
                               long long n, long long m, long long R) {
    const int lane = threadIdx.x & 31;
    const unsigned full = 0xffffffffu;
    const unsigned long long total = (unsigned long long)(R * n);

    while (true) {
        unsigned long long item = 0;
        if (lane == 0) item = atomicAdd(ctr, 1ULL);
        item = __shfl_sync(full, item, 0);
        if (item >= total) break;

        const long long k = (long long)item / n;
        const long long i = (long long)item - k * n;
        const int64_t start = row_ptr[i];
        const int64_t diag = row_ptr[i + 1] - 1;
        const double* Xk = X + k * n;

        // Own previous step must be final before this row's step k.
        if (lane == 0) {
            while (ld_flag(flags + i) < (int)k) { }
            __threadfence();
        }
        __syncwarp(full);

        double s = 0.0;
        for (int64_t p = start + lane; p < diag; p += 32) {
            const int c = col_idx[p];
            while (ld_flag(flags + c) < (int)(k + 1)) { }
            __threadfence();
            s += val[p] * __ldcg(Xk + c);
        }
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(full, s, off);

        if (lane == 0) {
            double rhs = b[i];
            const bool chain = (i % 4 == 0);
            long long j = 0;
            if (chain) {
                j = i / 4;
                rhs += 0.5 * z[k * m + j];
                if (k > 0) {
                    const long long r = 4 * (m - 1 - j);
                    while (ld_flag(flags + r) < (int)k) { }
                    __threadfence();
                    const double pv = __ldcg(X + (k - 1) * n + r);
                    rhs += 0.5 * (double)((pv > 0.0) - (pv < 0.0));
                }
            }
            const double xi = (rhs - s) / val[diag];
            X[k * n + i] = xi;
            if (chain) xs[k * m + j] = xi;
            if (k == R - 1) x[i] = xi;
            __threadfence();
            atomicExch(flags + i, (int)(k + 1));
        }
    }
}

extern "C" void sptrsv(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                       const double* b, const double* z, long long n, long long R,
                       double* x, double* xs) {
    if (n > g_cap) {
        if (g_flags) cudaFree(g_flags);
        cudaMalloc(&g_flags, n * sizeof(int));
        g_cap = n;
    }
    const long long total = R * n;
    if (total > g_xcap) {
        if (g_X) cudaFree(g_X);
        cudaMalloc(&g_X, total * sizeof(double));
        g_xcap = total;
    }
    if (!g_ctr) cudaMalloc(&g_ctr, sizeof(unsigned long long));

    cudaMemsetAsync(g_flags, 0, n * sizeof(int));
    cudaMemsetAsync(g_ctr, 0, sizeof(unsigned long long));

    const long long m = (n + 3) / 4;
    const int threads = 128;
    long long blocks = (total + 3) / 4;   // one warp per item, 4 warps per block
    if (blocks > 320) blocks = 320;
    if (blocks < 1) blocks = 1;

    sptrsv_persist<<<(unsigned)blocks, threads>>>(row_ptr, col_idx, val, b, z, x, xs, g_X,
                                                  g_flags, g_ctr, n, m, R);
}
