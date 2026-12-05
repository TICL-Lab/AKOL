#include <cstdint>
#include <climits>
#include <cuda_runtime.h>

#define SENT 0x7ff4dead0badf00dLL
#define FULLM 0xffffffffu

static long long* g_scr = nullptr;
static long long g_cap = 0;
static unsigned long long* g_ctr = nullptr;
static int g_grid = 0;

__device__ __forceinline__ long long ldv(const long long* p) {
    return *(volatile const long long*)p;
}
__device__ __forceinline__ double gatherx(const long long* cur, int c) {
    long long a = ldv(cur + c);
    while (a == SENT) a = ldv(cur + c);
    return __longlong_as_double(a);
}

__global__ void fill_sent(long long* p, long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x)
        p[i] = SENT;
}

__global__ void __launch_bounds__(256) solve_kernel(
    const int64_t* __restrict__ row_ptr, const int32_t* __restrict__ col_idx,
    const double* __restrict__ val, const double* __restrict__ b, const double* __restrict__ z,
    long long n, long long m, int R, long long* xout, long long* xscr, double* xs,
    unsigned int* claim, unsigned long long* done, int nchunks, int total)
{
    const int lane = threadIdx.x & 31;
    int passed = 0;
    while (true) {
        int t = 0;
        if (lane == 0) t = (int)atomicAdd(claim, 1u);
        t = __shfl_sync(FULLM, t, 0);
        if (t >= total) break;
        const int k = t / nchunks;
        const int c = t - k * nchunks;
        if (k > passed) {
            if (lane == 0) {
                unsigned long long tgt = (unsigned long long)k * (unsigned long long)n;
                while (*(volatile unsigned long long*)done < tgt) __nanosleep(64);
            }
            __syncwarp();
            __threadfence();
            passed = k;
        }
        const int sel = (R - 1 - k) & 1;
        long long* cur = sel == 0 ? xout : xscr;
        long long* nxt = sel == 0 ? xscr : xout;

        const long long cs = (long long)c * 32;
        const long long i = cs + lane;
        const bool valid = i < n;
        long long rs = 0, de = 0, ee = 0;
        double s = 0.0, rhs = 0.0, dval = 1.0;
        if (valid) {
            rs = row_ptr[i];
            de = row_ptr[i + 1] - 1;
            dval = val[de];
            rhs = b[i];
            if ((i & 3) == 0) {
                long long j = i >> 2;
                rhs += 0.5 * z[(long long)k * m + j];
                if (k > 0) {
                    double pv = __ldcg(xs + (long long)(k - 1) * m + (m - 1 - j));
                    rhs += 0.5 * (double)((pv > 0.0) - (pv < 0.0));
                }
            }
            long long e = de;
            const int csi = (int)cs;
            while (e > rs && col_idx[e - 1] >= csi) --e;
            ee = e;
        }
        const bool isLong = valid && (ee - rs) > 32;
        if (valid && !isLong) {
            long long p = rs;
            for (; p + 4 <= ee; p += 4) {
                int c0 = col_idx[p], c1 = col_idx[p + 1], c2 = col_idx[p + 2], c3 = col_idx[p + 3];
                double v0 = val[p], v1 = val[p + 1], v2 = val[p + 2], v3 = val[p + 3];
                long long a0 = ldv(cur + c0), a1 = ldv(cur + c1), a2 = ldv(cur + c2), a3 = ldv(cur + c3);
                while (a0 == SENT) a0 = ldv(cur + c0);
                while (a1 == SENT) a1 = ldv(cur + c1);
                while (a2 == SENT) a2 = ldv(cur + c2);
                while (a3 == SENT) a3 = ldv(cur + c3);
                s += v0 * __longlong_as_double(a0);
                s += v1 * __longlong_as_double(a1);
                s += v2 * __longlong_as_double(a2);
                s += v3 * __longlong_as_double(a3);
            }
            for (; p < ee; ++p) s += val[p] * gatherx(cur, col_idx[p]);
        }
        unsigned lm = __ballot_sync(FULLM, isLong);
        while (lm) {
            int l = __ffs(lm) - 1;
            lm &= lm - 1;
            long long s0 = __shfl_sync(FULLM, rs, l);
            long long e0 = __shfl_sync(FULLM, ee, l);
            double ps = 0.0;
            for (long long p = s0 + lane; p < e0; p += 32) ps += val[p] * gatherx(cur, col_idx[p]);
            for (int off = 16; off > 0; off >>= 1) ps += __shfl_xor_sync(FULLM, ps, off);
            if (lane == l) s += ps;
        }
        const bool hasInt = valid && ee < de;
        unsigned im = __ballot_sync(FULLM, hasInt);
        if (im) {
            long long ip = ee;
            int ncol = hasInt ? col_idx[ip] : INT_MAX;
            int hi = 31 - __clz(im);
            const int csi = (int)cs;
            for (int jj = 0; jj < hi; ++jj) {
                double xj = 0.0;
                if (lane == jj) xj = (rhs - s) / dval;
                xj = __shfl_sync(FULLM, xj, jj);
                if (ncol == csi + jj) {
                    s += val[ip] * xj;
                    ++ip;
                    ncol = ip < de ? col_idx[ip] : INT_MAX;
                }
            }
        }
        const double xv = (rhs - s) / dval;
        if (valid) {
            *(volatile long long*)(cur + i) = __double_as_longlong(xv);
            if (k + 1 < R) nxt[i] = SENT;
            if ((i & 3) == 0) xs[(long long)k * m + (i >> 2)] = xv;
        }
        __threadfence();
        __syncwarp();
        if (lane == 0) {
            long long cnt = n - cs;
            if (cnt > 32) cnt = 32;
            atomicAdd(done, (unsigned long long)cnt);
        }
    }
}

extern "C" void sptrsv(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                       const double* b, const double* z, long long n, long long R,
                       double* x, double* xs) {
    if (n <= 0 || R <= 0) return;
    if (n > g_cap) {
        if (g_scr) cudaFree(g_scr);
        cudaMalloc(&g_scr, n * sizeof(long long));
        g_cap = n;
    }
    if (!g_ctr) cudaMalloc(&g_ctr, 2 * sizeof(unsigned long long));
    if (g_grid == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        int sms = 40;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        int nb = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, solve_kernel, 256, 0);
        if (nb < 1) nb = 1;
        g_grid = nb * sms;
    }
    const long long m = (n + 3) / 4;
    const int nchunks = (int)((n + 31) / 32);
    const int total = (int)(R * (long long)nchunks);
    long long* xout = (long long*)x;
    cudaMemsetAsync(g_ctr, 0, 2 * sizeof(unsigned long long));
    long long* first = (((R - 1) & 1) == 0) ? xout : g_scr;
    {
        long long blocks = (n + 255) / 256;
        if (blocks > 4096) blocks = 4096;
        fill_sent<<<(unsigned)blocks, 256>>>(first, n);
    }
    int grid = g_grid;
    int need = (total + 7) / 8;
    if (grid > need) grid = need;
    if (grid < 1) grid = 1;
    solve_kernel<<<grid, 256>>>(row_ptr, col_idx, val, b, z, n, m, (int)R, xout, g_scr, xs,
                                (unsigned int*)g_ctr, g_ctr + 1, nchunks, total);
}
