// Chained sparse lower-triangular solves on GPU.
// One launch for all R steps. Work items (k, i) are claimed in step-major
// order in chunks of CHUNK items by warps. A warp only waits on items that
// were claimed earlier (earlier rows of the same step, the same row of the
// previous step, chain rows of the previous step), so it cannot deadlock.
// Per-row flags hold the last step that finished the row (monotone), and
// each step writes its own solution vector, so no value is overwritten while
// it is still needed.
#include <cstdint>
#include <cuda_runtime.h>

static int* g_flags = nullptr;
static int* g_ctr = nullptr;
static double* g_X = nullptr;
static long long g_capn = 0;
static size_t g_capX = 0;

#define CHUNK 16

__device__ __forceinline__ int ld_flag(const int* p) {
    return *(volatile const int*)p;
}

__global__ void __launch_bounds__(256)
sptrsv_all(const int64_t* __restrict__ row_ptr, const int32_t* __restrict__ col_idx,
           const double* __restrict__ val, const double* __restrict__ b,
           const double* __restrict__ z, double* __restrict__ x, double* __restrict__ xs,
           double* __restrict__ X, int* __restrict__ flags, int* __restrict__ ctr,
           long long n, long long m, int R) {
    const int lane = threadIdx.x & 31;
    const long long total = (long long)R * n;
    while (true) {
        int base = 0;
        if (lane == 0) base = atomicAdd(ctr, CHUNK);
        base = __shfl_sync(0xffffffffu, base, 0);
        if ((long long)base >= total) break;
        long long end = (long long)base + CHUNK;
        if (end > total) end = total;
        for (long long t = base; t < end; ++t) {
            const int k = (int)(t / n);
            const long long i = t - (long long)k * n;
            const int tag = k + 1;
            double* Xk = (k == R - 1) ? x : (X + (size_t)k * (size_t)n);

            // Lane 0: wait until row i finished step k-1 (keeps flags monotone).
            if (lane == 0) {
                while (ld_flag(&flags[i]) < k) { }
                __threadfence();
            }

            const int64_t start = row_ptr[i];
            const int64_t diag = row_ptr[i + 1] - 1;
            double s = 0.0;
            for (int64_t p = start + lane; p < diag; p += 32) {
                const int c = col_idx[p];
                while (ld_flag(&flags[c]) < tag) { }
                __threadfence();
                s += val[p] * __ldcg(&Xk[c]);
            }
            for (int off = 16; off > 0; off >>= 1)
                s += __shfl_down_sync(0xffffffffu, s, off);

            if (lane == 0) {
                double rhs = b[i];
                const bool chain = (i & 3) == 0;
                const long long j = i >> 2;
                if (chain) {
                    rhs += 0.5 * z[(long long)k * m + j];
                    if (k > 0) {
                        const long long r = 4 * (m - 1 - j);
                        while (ld_flag(&flags[r]) < k) { }
                        __threadfence();
                        const double pv = xs[(long long)(k - 1) * m + (m - 1 - j)];
                        rhs += 0.5 * (double)((pv > 0.0) - (pv < 0.0));
                    }
                }
                const double xi = (rhs - s) / val[diag];
                Xk[i] = xi;
                if (chain) xs[(long long)k * m + j] = xi;
                __threadfence();
                atomicExch(&flags[i], tag);
            }
        }
    }
}

extern "C" void sptrsv(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                       const double* b, const double* z, long long n, long long R,
                       double* x, double* xs) {
    const long long m = (n + 3) / 4;
    if (n > g_capn) {
        if (g_flags) cudaFree(g_flags);
        if (g_ctr) cudaFree(g_ctr);
        cudaMalloc(&g_flags, n * sizeof(int));
        cudaMalloc(&g_ctr, sizeof(int));
        g_capn = n;
    }
    size_t needX = (size_t)(R - 1) * (size_t)n;
    if (needX > g_capX) {
        if (g_X) cudaFree(g_X);
        size_t alloc = needX > 0 ? needX : 1;
        cudaMalloc(&g_X, alloc * sizeof(double));
        g_capX = needX;
    }
    cudaMemsetAsync(g_flags, 0, n * sizeof(int));
    cudaMemsetAsync(g_ctr, 0, sizeof(int));

    const int threads = 256;
    const int blocks = 160;
    sptrsv_all<<<blocks, threads>>>(row_ptr, col_idx, val, b, z, x, xs, g_X,
                                    g_flags, g_ctr, n, m, (int)R);
}
