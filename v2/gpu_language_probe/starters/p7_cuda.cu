// Starter (P7, CUDA C++): R forward substitutions, one kernel launch per
// step. One warp per row, rows in index order ("sync-free"): each lane takes
// every 32nd off-diagonal entry of the row, waits until the row it reads is
// final for this step (a per-row flag), and accumulates; the warp sums the
// lanes, lane 0 writes x[i] and then sets the row's flag. The flags are
// zeroed once per call; step k marks a final row with the value k + 1.
// Correct and simple; this is the file to make fast.
#include <cstdint>
#include <cuda_runtime.h>

static int* g_flags = nullptr;      // scratch kept between calls (allowed)
static long long g_cap = 0;

__global__ void sptrsv_step(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                            const double* b, const double* z, double* x, double* xs, int* flags,
                            long long n, long long m, int k) {
    const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;  // this warp's row
    const int lane = threadIdx.x % 32;
    if (i >= n) return;                       // whole warps leave together
    const int tag = k + 1;
    const int64_t start = row_ptr[i], diag = row_ptr[i + 1] - 1;   // diagonal stored last
    double s = 0.0;
    for (int64_t p = start + lane; p < diag; p += 32) {
        const int c = col_idx[p];
        while (atomicAdd(&flags[c], 0) != tag) { }   // wait until x[c] is final for step k
        __threadfence();
        s += val[p] * x[c];
    }
    for (int off = 16; off > 0; off /= 2) s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane == 0) {
        double rhs = b[i];
        if (i % 4 == 0) {
            const long long j = i / 4;
            rhs += 0.5 * z[k * m + j];
            if (k > 0) {
                const double pv = xs[(k - 1) * m + (m - 1 - j)];   // mirrored chain row of step k-1
                rhs += 0.5 * (double)((pv > 0.0) - (pv < 0.0));
            }
        }
        const double xi = (rhs - s) / val[diag];
        x[i] = xi;
        if (i % 4 == 0) xs[k * m + i / 4] = xi;
        __threadfence();
        atomicExch(&flags[i], tag);           // publish: x[i] is final for step k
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
    const int threads = 128;                  // 4 rows per block
    const long long blocks = (n * 32 + threads - 1) / threads;
    for (int k = 0; k < (int)R; ++k)
        sptrsv_step<<<(unsigned)blocks, threads>>>(row_ptr, col_idx, val, b, z, x, xs, g_flags, n, m, k);
}
