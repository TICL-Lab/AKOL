// Sync-free forward substitution, one kernel launch per step.
// Warp per row, rows in index order. Per-row flags hold the step tag (k+1)
// once x[row] is final for step k. Flags are zeroed once per call.
#include <cstdint>
#include <cuda_runtime.h>

static int* g_flags = nullptr;
static long long g_cap = 0;

__global__ void sptrsv_step(const int64_t* __restrict__ row_ptr,
                            const int32_t* __restrict__ col_idx,
                            const double* __restrict__ val,
                            const double* __restrict__ b,
                            const double* __restrict__ z,
                            double* x, double* xs, int* flags,
                            long long n, long long m, int k) {
    const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (i >= n) return;
    const int tag = k + 1;
    const int64_t start = row_ptr[i];
    const int64_t diag = row_ptr[i + 1] - 1;
    double s = 0.0;
    for (int64_t p = start + lane; p < diag; p += 32) {
        const int c = col_idx[p];
        const double v = val[p];
        // poll until x[c] is final for this step (flag is k or k+1 here)
        while (*((volatile int*)&flags[c]) < tag) { }
        __threadfence();
        s += v * __ldcg(&x[c]);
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
                const double pv = xs[(long long)(k - 1) * m + (m - 1 - j)];
                rhs += 0.5 * (double)((pv > 0.0) - (pv < 0.0));
            }
        }
        const double xi = (rhs - s) / val[diag];
        x[i] = xi;
        if (chain) xs[(long long)k * m + j] = xi;
        __threadfence();
        *((volatile int*)&flags[i]) = tag;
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
    cudaMemsetAsync(g_flags, 0, n * sizeof(int));
    const long long m = (n + 3) / 4;
    const int threads = 128;
    const long long blocks = (n * 32 + threads - 1) / threads;
    for (int k = 0; k < (int)R; ++k)
        sptrsv_step<<<(unsigned)blocks, threads>>>(row_ptr, col_idx, val, b, z, x, xs,
                                                   g_flags, n, m, k);
}
