#include <cstdint>
#include <cuda_runtime.h>

#define WPB 8
#define TPB (WPB * 32)
#define FULL 0xffffffffu

static int* g_flags = nullptr;
static long long g_fcap = 0;
static int* g_cnt = nullptr;
static int g_occBlocks = 0;

__global__ void __launch_bounds__(TPB)
sptrsv_step(const int64_t* __restrict__ row_ptr, const int32_t* __restrict__ col_idx,
            const double* __restrict__ val, const double* __restrict__ b,
            const double* __restrict__ z, double* x, double* xs, int* flags, int* counter,
            int n, int m, int G, int k) {
    __shared__ int s_rp[WPB][33];
    __shared__ double s_sum[WPB][32];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tag = k + 1;
    int lastg = -1;
    while (true) {
        int grp = 0;
        if (lane == 0) grp = atomicAdd(&counter[k], 1);
        grp = __shfl_sync(FULL, grp, 0);
        if (grp >= G) break;
        const int base = grp * 32;
        const int nr = min(32, n - base);
        const int64_t gstart = row_ptr[base];
        s_rp[w][lane] = (int)(row_ptr[base + min(lane, nr)] - gstart);
        if (lane == 0) s_rp[w][32] = (int)(row_ptr[base + nr] - gstart);
        s_sum[w][lane] = 0.0;
        __syncwarp();
        const int total = s_rp[w][32];
        const int32_t* gcol = col_idx + gstart;
        const double* gval = val + gstart;
        int row = 0;
        for (int q0 = 0; q0 < total; q0 += 32) {
            const int q = q0 + lane;
            double v = 0.0;
            int rr = 32;
            if (q < total) {
                while (s_rp[w][row + 1] <= q) row++;
                rr = row;
                const int c = gcol[q];
                if (c < base) {
                    const int g = c >> 5;
                    if (g != lastg) {
                        while (*((volatile int*)&flags[g]) < tag) { }
                        __threadfence();
                        lastg = g;
                    }
                    v = gval[q] * __ldcg(x + c);
                }
            }
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                double ov = __shfl_up_sync(FULL, v, off);
                int orr = __shfl_up_sync(FULL, rr, off);
                if (lane >= off && orr == rr) v += ov;
            }
            int nrr = __shfl_down_sync(FULL, rr, 1);
            bool tail = (q < total) && (lane == 31 || nrr != rr);
            if (tail) s_sum[w][rr] += v;
            __syncwarp();
        }
        // per-row: in-group dependencies
        double s = s_sum[w][lane];
        bool done = (lane >= nr);
        double xr = 0.0, rhs = 0.0, dval = 1.0, cv = 0.0;
        int p = 0, diag = 0, cc = 0;
        const int r = base + lane;
        if (!done) {
            diag = s_rp[w][lane + 1] - 1;
            const int st = s_rp[w][lane];
            dval = gval[diag];
            rhs = b[r];
            if ((r & 3) == 0) {
                const int j = r >> 2;
                rhs = rhs + 0.5 * z[(long long)k * m + j];
                if (k > 0) {
                    const double pv = xs[(long long)(k - 1) * m + (m - 1 - j)];
                    rhs = rhs + 0.5 * (double)((pv > 0.0) - (pv < 0.0));
                }
            }
            p = diag;
            while (p > st && gcol[p - 1] >= base) --p;
            if (p < diag) { cc = gcol[p]; cv = gval[p]; }
        }
        while (true) {
            unsigned dm = __ballot_sync(FULL, done);
            if (dm == FULL) break;
            int src = (!done && p < diag) ? (cc - base) : lane;
            double xv = __shfl_sync(FULL, xr, src);
            if (!done) {
                if (p < diag) {
                    if ((dm >> src) & 1u) {
                        s += cv * xv;
                        ++p;
                        if (p < diag) { cc = gcol[p]; cv = gval[p]; }
                    }
                }
                if (p == diag) {
                    xr = (rhs - s) / dval;
                    done = true;
                }
            }
        }
        if (lane < nr) {
            x[r] = xr;
            if ((r & 3) == 0) xs[(long long)k * m + (r >> 2)] = xr;
        }
        __threadfence();
        __syncwarp();
        if (lane == 0) {
            __threadfence();
            atomicExch(&flags[grp], tag);
        }
        __syncwarp();
    }
}

extern "C" void sptrsv(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                       const double* b, const double* z, long long n, long long R,
                       double* x, double* xs) {
    if (n <= 0 || R <= 0) return;
    const long long G = (n + 31) / 32;
    if (G > g_fcap) {
        if (g_flags) cudaFree(g_flags);
        cudaMalloc(&g_flags, G * sizeof(int));
        g_fcap = G;
    }
    if (!g_cnt) cudaMalloc(&g_cnt, 128 * sizeof(int));
    if (g_occBlocks == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        int sms = 40;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        int per = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, sptrsv_step, TPB, 0);
        if (per < 1) per = 1;
        g_occBlocks = sms * per;
    }
    cudaMemsetAsync(g_flags, 0, G * sizeof(int));
    cudaMemsetAsync(g_cnt, 0, 128 * sizeof(int));
    const long long m = (n + 3) / 4;
    long long blocks = (G + WPB - 1) / WPB;
    if (blocks > g_occBlocks) blocks = g_occBlocks;
    if (blocks < 1) blocks = 1;
    for (int k = 0; k < (int)R; ++k)
        sptrsv_step<<<(unsigned)blocks, TPB>>>(row_ptr, col_idx, val, b, z, x, xs, g_flags, g_cnt,
                                               (int)n, (int)m, (int)G, k);
}
