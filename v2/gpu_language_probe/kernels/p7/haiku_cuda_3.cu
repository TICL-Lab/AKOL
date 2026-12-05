// Chained sparse lower-triangular solves, all R steps in one kernel.
// Work item g = k*n + i (one warp per item), dispatched in increasing order,
// so every dependency (same step, lower row; previous step, mirrored chain row;
// previous step of the same row) has a smaller item index.
// flags[i] = number of steps finished for row i (monotone, published in order).
#include <cstdint>
#include <cuda_runtime.h>

static int* g_flags = nullptr;
static long long g_fcap = 0;
static double* g_scr = nullptr;
static long long g_scap = 0;

__device__ __forceinline__ int ld_flag(const int* p) {
    return *((volatile const int*)p);
}

__global__ void sptrsv_all(const int64_t* __restrict__ row_ptr, const int32_t* __restrict__ col_idx,
                           const double* __restrict__ val, const double* __restrict__ b,
                           const double* __restrict__ z, double* __restrict__ x,
                           double* __restrict__ scratch, double* __restrict__ xs,
                           int* __restrict__ flags, long long n, long long m, long long R) {
    const long long g = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (g >= R * n) return;
    const int lane = threadIdx.x & 31;
    const long long k = g / n;
    const long long i = g - k * n;
    double* Xk = (k == R - 1) ? x : (scratch + k * n);
    const int need = (int)k + 1;

    const int64_t start = row_ptr[i];
    const int64_t diag = row_ptr[i + 1] - 1;
    double s = 0.0;
    for (int64_t p = start + lane; p < diag; p += 32) {
        const int c = col_idx[p];
        while (ld_flag(&flags[c]) < need) { }
        __threadfence();
        s += val[p] * __ldcg(&Xk[c]);
    }
    __syncwarp();
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);

    if (lane == 0) {
        double rhs = b[i];
        if (i % 4 == 0) {
            const long long j = i / 4;
            rhs += 0.5 * z[k * m + j];
            if (k > 0) {
                const long long r = 4 * (m - 1 - j);
                while (ld_flag(&flags[r]) < (int)k) { }
                __threadfence();
                const double pv = __ldcg(&scratch[(k - 1) * n + r]);
                rhs += 0.5 * (double)((pv > 0.0) - (pv < 0.0));
            }
        }
        // keep publication order per row: step k-1 of row i must be published first
        while (ld_flag(&flags[i]) < (int)k) { }
        const double xi = (rhs - s) / val[diag];
        Xk[i] = xi;
        if (i % 4 == 0) xs[k * m + i / 4] = xi;
        __threadfence();
        atomicExch(&flags[i], (int)k + 1);
    }
}

extern "C" void sptrsv(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                       const double* b, const double* z, long long n, long long R,
                       double* x, double* xs) {
    if (n > g_fcap) {
        if (g_flags) cudaFree(g_flags);
        cudaMalloc(&g_flags, n * sizeof(int));
        g_fcap = n;
    }
    cudaMemsetAsync(g_flags, 0, n * sizeof(int));

    const long long need_scr = (R > 1 ? (R - 1) : 1) * n;
    if (need_scr > g_scap) {
        if (g_scr) cudaFree(g_scr);
        cudaMalloc(&g_scr, need_scr * sizeof(double));
        g_scap = need_scr;
    }

    const long long m = (n + 3) / 4;
    const int threads = 128;  // 4 warps per block
    const long long total_warps = R * n;
    const long long blocks = (total_warps + 3) / 4;
    sptrsv_all<<<(unsigned)blocks, threads>>>(row_ptr, col_idx, val, b, z, x, g_scr, xs,
                                              g_flags, n, m, R);
}
