#include <cstdint>
#include <cuda_runtime.h>
#include <cub/cub.cuh>

#define FULLM 0xffffffffu
constexpr int TPB = 256;
constexpr int TXS = 5;   // tile x = 32
constexpr int TYS = 3;   // tile y = 8
constexpr int TZS = 3;   // tile z = 8
constexpr int MAXBINS = 16384;

__device__ __forceinline__ void decomp(int c, int nx, int nxy, int& ix, int& iy, int& iz) {
    iz = c / nxy;
    int r = c - iz * nxy;
    iy = r / nx;
    ix = r - iy * nx;
}

__global__ void __launch_bounds__(TPB)
dep_kernel(const int32_t* __restrict__ cell, const double* __restrict__ fx,
           const double* __restrict__ fy, const double* __restrict__ fz,
           const double* __restrict__ q, double* __restrict__ rho,
           int n, int nx, int ny, int nz) {
    __shared__ double sm[TPB / 32][8][32];
    int p = blockIdx.x * TPB + threadIdx.x;
    bool valid = p < n;
    unsigned act = __ballot_sync(FULLM, valid);
    if (!valid) return;
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int c = __ldg(cell + p);
    double x1 = __ldg(fx + p), y1 = __ldg(fy + p), z1 = __ldg(fz + p), qq = __ldg(q + p);
    double x0 = 1.0 - x1, y0 = 1.0 - y1, z0 = 1.0 - z1;
    double a0 = qq * x0, a1 = qq * x1;
    double b00 = a0 * y0, b10 = a1 * y0, b01 = a0 * y1, b11 = a1 * y1;
    double v0 = b00 * z0, v1 = b10 * z0, v2 = b01 * z0, v3 = b11 * z0;
    double v4 = b00 * z1, v5 = b10 * z1, v6 = b01 * z1, v7 = b11 * z1;
    int nxy = nx * ny;
    int ix, iy, iz;
    decomp(c, nx, nxy, ix, iy, iz);
    int jx = (ix + 1 == nx) ? 0 : ix + 1;
    int jy = (iy + 1 == ny) ? 0 : iy + 1;
    int jz = (iz + 1 == nz) ? 0 : iz + 1;
    int oy0 = iy * nx, oy1 = jy * nx, oz0 = iz * nxy, oz1 = jz * nxy;
    unsigned m = __match_any_sync(act, c);
    if (m == FULLM) {
        bool b4 = lane & 16;
        double w0 = (b4 ? v4 : v0) + __shfl_xor_sync(FULLM, b4 ? v0 : v4, 16);
        double w1 = (b4 ? v5 : v1) + __shfl_xor_sync(FULLM, b4 ? v1 : v5, 16);
        double w2 = (b4 ? v6 : v2) + __shfl_xor_sync(FULLM, b4 ? v2 : v6, 16);
        double w3 = (b4 ? v7 : v3) + __shfl_xor_sync(FULLM, b4 ? v3 : v7, 16);
        bool b3 = lane & 8;
        double u0 = (b3 ? w2 : w0) + __shfl_xor_sync(FULLM, b3 ? w0 : w2, 8);
        double u1 = (b3 ? w3 : w1) + __shfl_xor_sync(FULLM, b3 ? w1 : w3, 8);
        bool b2 = lane & 4;
        double s = (b2 ? u1 : u0) + __shfl_xor_sync(FULLM, b2 ? u0 : u1, 4);
        s += __shfl_xor_sync(FULLM, s, 2);
        s += __shfl_xor_sync(FULLM, s, 1);
        if ((lane & 3) == 0) {
            int k = lane >> 2;
            int idx = ((k & 1) ? jx : ix) + ((k & 2) ? oy1 : oy0) + ((k & 4) ? oz1 : oz0);
            if (s != 0.0) atomicAdd(rho + idx, s);
        }
    } else {
        sm[w][0][lane] = v0; sm[w][1][lane] = v1; sm[w][2][lane] = v2; sm[w][3][lane] = v3;
        sm[w][4][lane] = v4; sm[w][5][lane] = v5; sm[w][6][lane] = v6; sm[w][7][lane] = v7;
        __syncwarp(act);
        int leader = __ffs(m) - 1;
        if (lane == leader) {
            unsigned rest = m & (m - 1);
            while (rest) {
                int j = __ffs(rest) - 1;
                rest &= rest - 1;
                v0 += sm[w][0][j]; v1 += sm[w][1][j]; v2 += sm[w][2][j]; v3 += sm[w][3][j];
                v4 += sm[w][4][j]; v5 += sm[w][5][j]; v6 += sm[w][6][j]; v7 += sm[w][7][j];
            }
            if (v0 != 0.0) atomicAdd(rho + ix + oy0 + oz0, v0);
            if (v1 != 0.0) atomicAdd(rho + jx + oy0 + oz0, v1);
            if (v2 != 0.0) atomicAdd(rho + ix + oy1 + oz0, v2);
            if (v3 != 0.0) atomicAdd(rho + jx + oy1 + oz0, v3);
            if (v4 != 0.0) atomicAdd(rho + ix + oy0 + oz1, v4);
            if (v5 != 0.0) atomicAdd(rho + jx + oy0 + oz1, v5);
            if (v6 != 0.0) atomicAdd(rho + ix + oy1 + oz1, v6);
            if (v7 != 0.0) atomicAdd(rho + jx + oy1 + oz1, v7);
        }
    }
}

__device__ __forceinline__ int bin_of(int c, int nx, int nxy, int nbx, int nby) {
    int ix, iy, iz;
    decomp(c, nx, nxy, ix, iy, iz);
    return (ix >> TXS) + nbx * ((iy >> TYS) + nby * (iz >> TZS));
}

__global__ void __launch_bounds__(TPB)
hist_kernel(const int32_t* __restrict__ cell, int n, int nx, int nxy, int nbx, int nby,
            int* __restrict__ cnt, int* __restrict__ stats) {
    int p = blockIdx.x * TPB + threadIdx.x;
    bool valid = p < n;
    unsigned act = __ballot_sync(FULLM, valid);
    if (!valid) return;
    int lane = threadIdx.x & 31;
    int c = __ldg(cell + p);
    bool desc = (p > 0) && (__ldg(cell + p - 1) > c);
    unsigned d = __ballot_sync(act, desc);
    int b = bin_of(c, nx, nxy, nbx, nby);
    unsigned m = __match_any_sync(act, b);
    if (lane == __ffs(m) - 1) {
        int old = atomicAdd(cnt + b, __popc(m));
        if (old == 0) atomicAdd(stats, 1);
    }
    if (lane == __ffs(act) - 1 && d) atomicAdd(stats + 1, __popc(d));
}

__global__ void scan_kernel(const int* __restrict__ cnt, int* __restrict__ cur, int nb) {
    typedef cub::BlockScan<int, 1024> BS;
    __shared__ typename BS::TempStorage ts;
    int ipt = (nb + 1023) / 1024;
    int t = threadIdx.x;
    int s = 0;
    for (int i = 0; i < ipt; i++) {
        int idx = t * ipt + i;
        if (idx < nb) s += cnt[idx];
    }
    int ex;
    BS(ts).ExclusiveSum(s, ex);
    for (int i = 0; i < ipt; i++) {
        int idx = t * ipt + i;
        if (idx < nb) { cur[idx] = ex; ex += cnt[idx]; }
    }
}

__global__ void __launch_bounds__(TPB)
scatter_kernel(const int32_t* __restrict__ cell, const double* __restrict__ fx,
               const double* __restrict__ fy, const double* __restrict__ fz,
               const double* __restrict__ q, int n, int nx, int nxy, int nbx, int nby,
               int* __restrict__ cur, int32_t* __restrict__ sc, double* __restrict__ sfx,
               double* __restrict__ sfy, double* __restrict__ sfz, double* __restrict__ sq) {
    int p = blockIdx.x * TPB + threadIdx.x;
    bool valid = p < n;
    unsigned act = __ballot_sync(FULLM, valid);
    if (!valid) return;
    int lane = threadIdx.x & 31;
    int c = __ldg(cell + p);
    double a = __ldg(fx + p), b2 = __ldg(fy + p), cc = __ldg(fz + p), qq = __ldg(q + p);
    int b = bin_of(c, nx, nxy, nbx, nby);
    unsigned m = __match_any_sync(act, b);
    int leader = __ffs(m) - 1;
    int base = 0;
    if (lane == leader) base = atomicAdd(cur + b, __popc(m));
    base = __shfl_sync(act, base, leader);
    int pos = base + __popc(m & ((1u << lane) - 1u));
    sc[pos] = c; sfx[pos] = a; sfy[pos] = b2; sfz[pos] = cc; sq[pos] = qq;
}

static int32_t* g_sc = nullptr;
static double* g_sfx = nullptr;
static double* g_sfy = nullptr;
static double* g_sfz = nullptr;
static double* g_sq = nullptr;
static long long g_cap = 0;
static int* g_cnt = nullptr;
static int* g_cur = nullptr;
static int* g_host = nullptr;

extern "C" void deposit(const int32_t* cell, const double* fx, const double* fy, const double* fz,
                        const double* q, double* rho, long long npart, long long nx, long long ny,
                        long long nz) {
    int NX = (int)nx, NY = (int)ny, NZ = (int)nz;
    long long ncell = nx * ny * nz;
    cudaMemsetAsync(rho, 0, (size_t)ncell * sizeof(double), 0);
    if (npart <= 0) return;
    int n = (int)npart;
    int nxy = NX * NY;
    int blocks = (n + TPB - 1) / TPB;

    bool direct = (ncell * 8LL <= 3LL * 1024 * 1024) || (n < 131072);
    if (!direct) {
        int nbx = (NX + (1 << TXS) - 1) >> TXS;
        int nby = (NY + (1 << TYS) - 1) >> TYS;
        int nbz = (NZ + (1 << TZS) - 1) >> TZS;
        int nbins = nbx * nby * nbz;
        if (nbins <= MAXBINS) {
            if (!g_cnt) {
                cudaMalloc(&g_cnt, (MAXBINS + 2) * sizeof(int));
                cudaMalloc(&g_cur, (MAXBINS + 2) * sizeof(int));
                cudaMallocHost(&g_host, 2 * sizeof(int));
            }
            cudaMemsetAsync(g_cnt, 0, (nbins + 2) * sizeof(int), 0);
            hist_kernel<<<blocks, TPB>>>(cell, n, NX, nxy, nbx, nby, g_cnt, g_cnt + nbins);
            cudaMemcpy(g_host, g_cnt + nbins, 2 * sizeof(int), cudaMemcpyDeviceToHost);
            int touched = g_host[0];
            long long descents = g_host[1];
            if (descents * 16 < (long long)n || touched <= 128) {
                direct = true;
            } else {
                if (g_cap < npart) {
                    if (g_sc) { cudaFree(g_sc); cudaFree(g_sfx); cudaFree(g_sfy); cudaFree(g_sfz); cudaFree(g_sq); }
                    cudaMalloc(&g_sc, (size_t)npart * sizeof(int32_t));
                    cudaMalloc(&g_sfx, (size_t)npart * sizeof(double));
                    cudaMalloc(&g_sfy, (size_t)npart * sizeof(double));
                    cudaMalloc(&g_sfz, (size_t)npart * sizeof(double));
                    cudaMalloc(&g_sq, (size_t)npart * sizeof(double));
                    g_cap = npart;
                }
                scan_kernel<<<1, 1024>>>(g_cnt, g_cur, nbins);
                scatter_kernel<<<blocks, TPB>>>(cell, fx, fy, fz, q, n, NX, nxy, nbx, nby, g_cur,
                                                g_sc, g_sfx, g_sfy, g_sfz, g_sq);
                dep_kernel<<<blocks, TPB>>>(g_sc, g_sfx, g_sfy, g_sfz, g_sq, rho, n, NX, NY, NZ);
                return;
            }
        } else {
            direct = true;
        }
    }
    dep_kernel<<<blocks, TPB>>>(cell, fx, fy, fz, q, rho, n, NX, NY, NZ);
}
