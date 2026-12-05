// Sync-free forward substitution, one launch per step.
// - Each block takes a ticket (atomic counter per step), so blocks run in row order.
// - A block owns 256 consecutive rows; a warp owns 32 consecutive rows.
// - x values are polled directly: the target buffer is pre-filled with an
//   all-ones NaN sentinel, so the value and the "ready" flag are one load.
//   Two buffers alternate; a step resets the other buffer as it writes.
// - Dependencies on earlier warps of the same block go through shared memory.
// - Dependencies inside the warp are resolved with a shuffle wavefront.
#include <cstdint>
#include <cuda_runtime.h>

#define FULLM 0xffffffffu
#define RPB 256
#define LONG_T 32

__device__ __forceinline__ bool is_sent(double v) { return __double_as_longlong(v) == -1LL; }

__device__ __forceinline__ double spinv(const volatile double* p, double v) {
    while (is_sent(v)) v = *p;
    return v;
}

__global__ void __launch_bounds__(256)
step_kernel(const int64_t* __restrict__ row_ptr, const int32_t* __restrict__ col_idx,
            const double* __restrict__ val, const double* __restrict__ b,
            const double* __restrict__ z, double* tgt, double* oth, double* xs,
            int* ctr, int n, int m, int k)
{
    __shared__ double xsh[RPB];
    __shared__ int s_t;
    if (threadIdx.x == 0) s_t = atomicAdd(&ctr[k], 1);
    xsh[threadIdx.x] = __longlong_as_double(-1LL);
    __syncthreads();
    const int bb = s_t * RPB;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int base = bb + warp * 32;
    if (base >= n) return;
    const int i = base + lane;
    const bool active = i < n;
    volatile double* vsh = xsh;
    const volatile double* vg = tgt;

#define XP(c) (((c) >= bb) ? (const volatile double*)(vsh + ((c) - bb)) : (vg + (c)))

    long long lo = 0, diag = 0;
    double rhs = 0.0, inv = 0.0;
    if (active) {
        lo = row_ptr[i];
        diag = row_ptr[i + 1] - 1;
        inv = 1.0 / val[diag];
        rhs = b[i];
        if ((i & 3) == 0) {
            int j = i >> 2;
            rhs += 0.5 * z[(long long)k * m + j];
            if (k > 0) {
                double pv = xs[(long long)(k - 1) * m + (m - 1 - j)];
                rhs += 0.5 * (double)((pv > 0.0) - (pv < 0.0));
            }
        }
    }
    // split: in-warp tail [pin, diag), external [lo, pin)
    long long pin = diag;
    unsigned bits = 0;
    while (pin > lo) {
        int c = col_idx[pin - 1];
        if (c < base) break;
        bits |= 1u << (c - base);
        --pin;
    }
    const long long len = pin - lo;
    double s = 0.0;

    // long rows: whole warp cooperates
    unsigned lm = __ballot_sync(FULLM, len > LONG_T);
    while (lm) {
        int r = __ffs(lm) - 1;
        lm &= lm - 1;
        long long a = __shfl_sync(FULLM, lo, r);
        long long e = __shfl_sync(FULLM, pin, r);
        double t = 0.0;
        long long p = a + lane;
        for (; p + 96 < e; p += 128) {
            int c0 = col_idx[p], c1 = col_idx[p + 32], c2 = col_idx[p + 64], c3 = col_idx[p + 96];
            double v0 = val[p], v1 = val[p + 32], v2 = val[p + 64], v3 = val[p + 96];
            const volatile double* q0 = XP(c0);
            const volatile double* q1 = XP(c1);
            const volatile double* q2 = XP(c2);
            const volatile double* q3 = XP(c3);
            double x0 = *q0, x1 = *q1, x2 = *q2, x3 = *q3;
            x0 = spinv(q0, x0); x1 = spinv(q1, x1); x2 = spinv(q2, x2); x3 = spinv(q3, x3);
            t = fma(v0, x0, t); t = fma(v1, x1, t); t = fma(v2, x2, t); t = fma(v3, x3, t);
        }
        for (; p < e; p += 32) {
            int c0 = col_idx[p];
            double v0 = val[p];
            const volatile double* q0 = XP(c0);
            double x0 = *q0;
            x0 = spinv(q0, x0);
            t = fma(v0, x0, t);
        }
        for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(FULLM, t, off);
        if (lane == r) s = t;
    }

    // short rows: one lane per row
    if (len <= LONG_T) {
        long long p = lo;
        for (; p + 4 <= pin; p += 4) {
            int c0 = col_idx[p], c1 = col_idx[p + 1], c2 = col_idx[p + 2], c3 = col_idx[p + 3];
            double v0 = val[p], v1 = val[p + 1], v2 = val[p + 2], v3 = val[p + 3];
            const volatile double* q0 = XP(c0);
            const volatile double* q1 = XP(c1);
            const volatile double* q2 = XP(c2);
            const volatile double* q3 = XP(c3);
            double x0 = *q0, x1 = *q1, x2 = *q2, x3 = *q3;
            x0 = spinv(q0, x0); x1 = spinv(q1, x1); x2 = spinv(q2, x2); x3 = spinv(q3, x3);
            s = fma(v0, x0, s); s = fma(v1, x1, s); s = fma(v2, x2, s); s = fma(v3, x3, s);
        }
        for (; p < pin; ++p) {
            int c0 = col_idx[p];
            double v0 = val[p];
            const volatile double* q0 = XP(c0);
            double x0 = *q0;
            x0 = spinv(q0, x0);
            s = fma(v0, x0, s);
        }
    }
    __syncwarp();

    double y = (rhs - s) * inv;

    // in-warp dependencies
    unsigned need = bits;
    for (int off = 16; off > 0; off >>= 1) need |= __shfl_xor_sync(FULLM, need, off);
    if (need) {
        long long q = pin;
        int nc = 32;
        double w = 0.0;
        if (q < diag) { nc = col_idx[q] - base; w = val[q] * inv; }
        while (need) {
            int t = __ffs(need) - 1;
            need &= need - 1;
            double xt = __shfl_sync(FULLM, y, t);
            if (nc == t) {
                y = fma(-w, xt, y);
                ++q;
                if (q < diag) { nc = col_idx[q] - base; w = val[q] * inv; }
                else nc = 32;
            }
        }
    }

    if (active) {
        *(volatile double*)(tgt + i) = y;
        vsh[i - bb] = y;
        oth[i] = __longlong_as_double(-1LL);
        if ((i & 3) == 0) xs[(long long)k * m + (i >> 2)] = y;
    }
#undef XP
}

static double* g_y = nullptr;
static long long g_cap = 0;
static int* g_ctr = nullptr;
static long long g_rcap = 0;

extern "C" void sptrsv(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                       const double* b, const double* z, long long n, long long R,
                       double* x, double* xs) {
    if (n <= 0 || R <= 0) return;
    if (n > g_cap) {
        if (g_y) cudaFree(g_y);
        cudaMalloc(&g_y, n * sizeof(double));
        g_cap = n;
    }
    if (R > g_rcap) {
        if (g_ctr) cudaFree(g_ctr);
        long long rc = R > 64 ? R : 64;
        cudaMalloc(&g_ctr, rc * sizeof(int));
        g_rcap = rc;
    }
    const int ni = (int)n;
    const int m = (int)((n + 3) / 4);
    cudaMemsetAsync(g_ctr, 0, R * sizeof(int));
    double* T0 = (((R - 1) & 1) == 0) ? x : g_y;
    cudaMemsetAsync(T0, 0xFF, n * sizeof(double));
    const unsigned blocks = (unsigned)((n + RPB - 1) / RPB);
    for (int k = 0; k < (int)R; ++k) {
        double* T = (((R - 1 - k) & 1) == 0) ? x : g_y;
        double* O = (T == x) ? g_y : x;
        step_kernel<<<blocks, RPB>>>(row_ptr, col_idx, val, b, z, T, O, xs, g_ctr, ni, m, k);
    }
}
