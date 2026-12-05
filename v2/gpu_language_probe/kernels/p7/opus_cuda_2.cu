#include <cstdint>
#include <cuda_runtime.h>

#define SENT 0xFFFFFFFFFFFFFFFFULL
#define LONGROW 32
#define WPB 4

static double* g_buf = nullptr;     // 2*n
static double* g_inv = nullptr;     // n
static unsigned long long* g_cnt = nullptr;  // 64 counters
static long long g_cap = 0;
static int g_maxBlocks = 0;

__global__ void inv_diag_kernel(const int64_t* __restrict__ row_ptr, const double* __restrict__ val,
                                double* __restrict__ inv, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) inv[i] = 1.0 / val[row_ptr[i + 1] - 1];
}

__device__ __forceinline__ unsigned long long ldv(const volatile unsigned long long* vcur,
                                                  const volatile unsigned long long* vsh,
                                                  int c, long long g0) {
    return ((long long)c >= g0) ? vsh[(int)((long long)c - g0)] : vcur[c];
}

__device__ __forceinline__ double accum(int64_t p, int64_t e, int stride,
                                        const int* __restrict__ col, const double* __restrict__ val,
                                        const volatile unsigned long long* vcur,
                                        const volatile unsigned long long* vsh, long long g0) {
    double s = 0.0;
    for (; p < e; p += 4 * (int64_t)stride) {
        int c[4]; double v[4]; unsigned long long u[4];
#pragma unroll
        for (int q = 0; q < 4; q++) {
            int64_t pp = p + (int64_t)q * stride;
            if (pp < e) { c[q] = __ldg(col + pp); v[q] = __ldg(val + pp); }
            else { c[q] = -1; v[q] = 0.0; }
        }
#pragma unroll
        for (int q = 0; q < 4; q++) u[q] = (c[q] >= 0) ? ldv(vcur, vsh, c[q], g0) : 0ULL;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            if (c[q] >= 0) {
                while (u[q] == SENT) u[q] = ldv(vcur, vsh, c[q], g0);
                s = fma(v[q], __longlong_as_double((long long)u[q]), s);
            }
        }
    }
    return s;
}

__global__ void __launch_bounds__(128)
step_kernel(const int64_t* __restrict__ row_ptr, const int* __restrict__ col_idx,
            const double* __restrict__ val, const double* __restrict__ invd,
            const double* __restrict__ b, const double* __restrict__ z,
            double* cur, double* nxt, double* x, double* xs,
            unsigned long long* counter, long long n, long long m, int k,
            long long ngroups, int last) {
    __shared__ unsigned long long sh[WPB][32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    volatile unsigned long long* vsh = sh[w];
    volatile unsigned long long* vcur = (volatile unsigned long long*)cur;
    unsigned long long* unxt = (unsigned long long*)nxt;
    const unsigned FULL = 0xffffffffu;

    while (true) {
        long long g = 0;
        if (lane == 0) g = (long long)atomicAdd(counter, 1ULL);
        g = __shfl_sync(FULL, g, 0);
        if (g >= ngroups) break;
        const long long g0 = g * 32;
        const long long i = g0 + lane;
        const bool valid = i < n;
        int64_t rs = 0, re = 0;
        double rhs = 0.0, inv = 0.0;
        if (valid) {
            rs = row_ptr[i]; re = row_ptr[i + 1] - 1;
            rhs = b[i];
            if ((i & 3) == 0) {
                long long j = i >> 2;
                rhs = rhs + 0.5 * z[(long long)k * m + j];
                if (k > 0) {
                    double pv = xs[(long long)(k - 1) * m + (m - 1 - j)];
                    rhs = rhs + 0.5 * (double)((pv > 0.0) - (pv < 0.0));
                }
            }
            inv = invd[i];
        }
        const bool lng = valid && (re - rs > LONGROW);
        const unsigned lmask = __ballot_sync(FULL, lng);
        vsh[lane] = SENT;
        __syncwarp();

        int start = 0;
        while (true) {
            unsigned rem = lmask & (FULL << start);
            int end = rem ? (__ffs(rem) - 1) : 32;
            if (valid && lane >= start && lane < end) {
                double s = accum(rs, re, 1, col_idx, val, vcur, vsh, g0);
                double xi = (rhs - s) * inv;
                unsigned long long bits = (unsigned long long)__double_as_longlong(xi);
                vsh[lane] = bits;
                vcur[i] = bits;
                unxt[i] = SENT;
                if ((i & 3) == 0) xs[(long long)k * m + (i >> 2)] = xi;
                if (last) x[i] = xi;
            }
            __syncwarp();
            if (end >= 32) break;
            // cooperative long row at lane 'end'
            int64_t crs = __shfl_sync(FULL, rs, end);
            int64_t cre = __shfl_sync(FULL, re, end);
            double s = accum(crs + lane, cre, 32, col_idx, val, vcur, vsh, g0);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(FULL, s, off);
            if (lane == end) {
                double xi = (rhs - s) * inv;
                unsigned long long bits = (unsigned long long)__double_as_longlong(xi);
                vsh[lane] = bits;
                vcur[i] = bits;
                unxt[i] = SENT;
                if ((i & 3) == 0) xs[(long long)k * m + (i >> 2)] = xi;
                if (last) x[i] = xi;
            }
            __syncwarp();
            start = end + 1;
            if (start >= 32) break;
        }
    }
}

extern "C" void sptrsv(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                       const double* b, const double* z, long long n, long long R,
                       double* x, double* xs) {
    if (n <= 0 || R <= 0) return;
    if (n > g_cap) {
        if (g_buf) cudaFree(g_buf);
        if (g_inv) cudaFree(g_inv);
        cudaMalloc(&g_buf, 2 * n * sizeof(double));
        cudaMalloc(&g_inv, n * sizeof(double));
        g_cap = n;
    }
    if (!g_cnt) cudaMalloc(&g_cnt, 64 * sizeof(unsigned long long));
    if (g_maxBlocks == 0) {
        int dev = 0; cudaGetDevice(&dev);
        int sms = 40; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        int occ = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, step_kernel, 128, 0);
        if (occ < 1) occ = 1;
        g_maxBlocks = sms * occ;
    }
    const long long m = (n + 3) / 4;
    double* buf0 = g_buf;
    double* buf1 = g_buf + n;
    cudaMemsetAsync(buf0, 0xFF, n * sizeof(double));
    cudaMemsetAsync(g_cnt, 0, 64 * sizeof(unsigned long long));
    inv_diag_kernel<<<(unsigned)((n + 255) / 256), 256>>>(row_ptr, val, g_inv, n);

    const long long ngroups = (n + 31) / 32;
    long long blocks = (ngroups + WPB - 1) / WPB;
    if (blocks > g_maxBlocks) blocks = g_maxBlocks;
    if (blocks < 1) blocks = 1;
    for (int k = 0; k < (int)R; ++k) {
        double* cur = (k & 1) ? buf1 : buf0;
        double* nx = (k & 1) ? buf0 : buf1;
        step_kernel<<<(unsigned)blocks, 128>>>(row_ptr, col_idx, val, g_inv, b, z, cur, nx, x, xs,
                                               g_cnt + k, n, m, k, ngroups, (k == (int)R - 1) ? 1 : 0);
    }
}
