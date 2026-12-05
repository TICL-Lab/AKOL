// CIC charge deposition on a periodic 3D mesh, CUDA C++ for the T4 (sm_75).
//
// Three paths, chosen on the host from the sizes:
//   C: small mesh (<= 6144 cells). Each block keeps the whole mesh in shared
//      memory, then adds its nonzero cells to rho with atomics.
//   A: few particles. Global atomics, after combining particles of the same
//      cell within a warp.
//   B: many particles. Counting sort into 16x8x8 tiles. Each block
//      accumulates a tile plus its halo in shared memory, then flushes the
//      nonzero cells with coalesced atomics.
//
// Every product q*wx*wy*wz is formed with __dmul_rn, so no FMA contraction.
// After that, only additions are reordered, which the tolerance allows.
#include <cstdint>
#include <cuda_runtime.h>

#define FULLMASK 0xffffffffu
constexpr int TX = 16, TY = 8, TZ = 8;
constexpr int SX = TX + 1, SY = TY + 1, SZ = TZ + 1;
constexpr int SACC = SX * SY * SZ;  // 1377

__device__ __forceinline__ void weights8(double fx, double fy, double fz, double q, double (&v)[8]) {
    double wx0 = __dsub_rn(1.0, fx), wy0 = __dsub_rn(1.0, fy), wz0 = __dsub_rn(1.0, fz);
    double qz0 = __dmul_rn(q, wz0), qz1 = __dmul_rn(q, fz);
    double a00 = __dmul_rn(qz0, wy0), a10 = __dmul_rn(qz0, fy);
    double a01 = __dmul_rn(qz1, wy0), a11 = __dmul_rn(qz1, fy);
    v[0] = __dmul_rn(a00, wx0); v[1] = __dmul_rn(a00, fx);
    v[2] = __dmul_rn(a10, wx0); v[3] = __dmul_rn(a10, fx);
    v[4] = __dmul_rn(a01, wx0); v[5] = __dmul_rn(a01, fx);
    v[6] = __dmul_rn(a11, wx0); v[7] = __dmul_rn(a11, fx);
}

// Sum v over the lanes in `peers`; the lowest lane of the group gets the total.
// The whole warp must call this.
__device__ __forceinline__ void reduce_peers8(unsigned peers, double (&v)[8]) {
    int lane = threadIdx.x & 31;
    unsigned rel_pos = __popc(peers & ((1u << lane) - 1u));
    unsigned rest = peers & (0xfffffffeu << lane);
    while (__any_sync(FULLMASK, rest != 0u)) {
        int next = __ffs(rest);
        int src = next ? next - 1 : lane;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            double t = __shfl_sync(FULLMASK, v[k], src);
            if (next) v[k] = __dadd_rn(v[k], t);
        }
        unsigned done = rel_pos & 1u;
        rest &= __ballot_sync(FULLMASK, !done);
        rel_pos >>= 1;
    }
}

__device__ __forceinline__ void cell_targets(int c, int nx, int ny, int nz, int (&idx)[8]) {
    int ix = c % nx; int r = c / nx; int iy = r % ny; int iz = r / ny;
    int jx = ix + 1; if (jx == nx) jx = 0;
    int jy = iy + 1; if (jy == ny) jy = 0;
    int jz = iz + 1; if (jz == nz) jz = 0;
    int r00 = nx * (iy + ny * iz), r10 = nx * (jy + ny * iz);
    int r01 = nx * (iy + ny * jz), r11 = nx * (jy + ny * jz);
    idx[0] = ix + r00; idx[1] = jx + r00; idx[2] = ix + r10; idx[3] = jx + r10;
    idx[4] = ix + r01; idx[5] = jx + r01; idx[6] = ix + r11; idx[7] = jx + r11;
}

// ---------------- Path A: aggregated global atomics ----------------
__global__ void depA(const int32_t* __restrict__ cell, const double* __restrict__ fx,
                     const double* __restrict__ fy, const double* __restrict__ fz,
                     const double* __restrict__ q, double* rho, int npart, int nx, int ny, int nz) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    bool valid = p < npart;
    int c = valid ? cell[p] : -1;
    double v[8];
    if (valid) weights8(fx[p], fy[p], fz[p], q[p], v);
    else {
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = 0.0;
    }
    unsigned peers = __match_any_sync(FULLMASK, c);
    if (__any_sync(FULLMASK, peers != (1u << lane))) reduce_peers8(peers, v);
    if (valid && (__ffs(peers) - 1) == lane) {
        int idx[8];
        cell_targets(c, nx, ny, nz, idx);
#pragma unroll
        for (int k = 0; k < 8; ++k) atomicAdd(&rho[idx[k]], v[k]);
    }
}

// ---------------- Path C: whole mesh in shared memory ----------------
__global__ void depC(const int32_t* __restrict__ cell, const double* __restrict__ fx,
                     const double* __restrict__ fy, const double* __restrict__ fz,
                     const double* __restrict__ q, double* rho, int npart, int nx, int ny, int nz,
                     int ncell) {
    extern __shared__ double sacc[];
    int tid = threadIdx.x;
    int lane = tid & 31;
    for (int i = tid; i < ncell; i += blockDim.x) sacc[i] = 0.0;
    __syncthreads();
    int stride = gridDim.x * blockDim.x;
    for (int base = blockIdx.x * blockDim.x; base < npart; base += stride) {
        int p = base + tid;
        bool valid = p < npart;
        int c = valid ? cell[p] : -1;
        double v[8];
        if (valid) weights8(fx[p], fy[p], fz[p], q[p], v);
        else {
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = 0.0;
        }
        unsigned peers = __match_any_sync(FULLMASK, c);
        if (__any_sync(FULLMASK, peers != (1u << lane))) reduce_peers8(peers, v);
        if (valid && (__ffs(peers) - 1) == lane) {
            int idx[8];
            cell_targets(c, nx, ny, nz, idx);
#pragma unroll
            for (int k = 0; k < 8; ++k) atomicAdd(&sacc[idx[k]], v[k]);
        }
    }
    __syncthreads();
    for (int i = tid; i < ncell; i += blockDim.x) {
        double val = sacc[i];
        if (val != 0.0) atomicAdd(&rho[i], val);
    }
}

// ---------------- Path B: tile binning ----------------
__device__ __forceinline__ int tile_of(int c, int nx, int ny, int ntx, int nty, int& local) {
    int ix = c % nx; int r = c / nx; int iy = r % ny; int iz = r / ny;
    local = (ix & 15) | ((iy & 7) << 4) | ((iz & 7) << 7);
    return (ix >> 4) + ntx * ((iy >> 3) + nty * (iz >> 3));
}

__global__ void binCount(const int32_t* __restrict__ cell, int npart, int nx, int ny, int ntx,
                         int nty, int* cnt, int* rank) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    bool valid = p < npart;
    int tile = -1;
    if (valid) {
        int loc;
        tile = tile_of(cell[p], nx, ny, ntx, nty, loc);
    }
    unsigned peers = __match_any_sync(FULLMASK, tile);
    int leader = __ffs(peers) - 1;
    int rk = __popc(peers & ((1u << lane) - 1u));
    int base = 0;
    if (lane == leader && valid) base = atomicAdd(&cnt[tile], __popc(peers));
    base = __shfl_sync(FULLMASK, base, leader);
    if (valid) rank[p] = base + rk;
}

__global__ void scanTiles(const int* __restrict__ cnt, int* tstart, int n) {
    __shared__ int s[1024];
    int tid = threadIdx.x;
    int chunk = (n + 1023) / 1024;
    int lo = tid * chunk;
    int hi = min(n, lo + chunk);
    int sum = 0;
    for (int i = lo; i < hi; ++i) sum += cnt[i];
    s[tid] = sum;
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
        int t = tid >= off ? s[tid - off] : 0;
        __syncthreads();
        s[tid] += t;
        __syncthreads();
    }
    int run = s[tid] - sum;
    for (int i = lo; i < hi; ++i) { tstart[i] = run; run += cnt[i]; }
    if (tid == 1023) tstart[n] = s[1023];
}

__global__ void binScatter(const int32_t* __restrict__ cell, const double* __restrict__ fx,
                           const double* __restrict__ fy, const double* __restrict__ fz,
                           const double* __restrict__ q, const int* __restrict__ rank,
                           const int* __restrict__ tstart, int* key, double2* pay, int npart,
                           int nx, int ny, int ntx, int nty) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npart) return;
    int loc;
    int tile = tile_of(cell[p], nx, ny, ntx, nty, loc);
    int pos = tstart[tile] + rank[p];
    key[pos] = (tile << 10) | loc;
    pay[2 * (size_t)pos] = make_double2(fx[p], fy[p]);
    pay[2 * (size_t)pos + 1] = make_double2(fz[p], q[p]);
}

__global__ void __launch_bounds__(256) depB(const int* __restrict__ key, const double2* __restrict__ pay,
                                            const int* __restrict__ tstart, double* rho, int npart,
                                            int nx, int ny, int nz, int ntx, int nty, int CH) {
    __shared__ double acc[SACC];
    int tid = threadIdx.x;
    int lane = tid & 31;
    for (int j = tid; j < SACC; j += blockDim.x) acc[j] = 0.0;
    __syncthreads();
    int a = blockIdx.x * CH;
    int b = min(npart, a + CH);
    int pos = a;
    while (pos < b) {
        int t = key[pos] >> 10;
        int segEnd = min(b, tstart[t + 1]);
        for (int base = pos; base < segEnd; base += blockDim.x) {
            int i = base + tid;
            bool valid = i < segEnd;
            int loc = -1;
            double v[8];
            if (valid) {
                loc = key[i] & 1023;
                double2 a0 = pay[2 * (size_t)i];
                double2 a1 = pay[2 * (size_t)i + 1];
                weights8(a0.x, a0.y, a1.x, a1.y, v);
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = 0.0;
            }
            unsigned peers = __match_any_sync(FULLMASK, loc);
            if (__any_sync(FULLMASK, peers != (1u << lane))) reduce_peers8(peers, v);
            if (valid && (__ffs(peers) - 1) == lane) {
                int s = (loc & 15) + SX * (((loc >> 4) & 7) + SY * (loc >> 7));
                atomicAdd(&acc[s], v[0]);
                atomicAdd(&acc[s + 1], v[1]);
                atomicAdd(&acc[s + SX], v[2]);
                atomicAdd(&acc[s + SX + 1], v[3]);
                atomicAdd(&acc[s + SX * SY], v[4]);
                atomicAdd(&acc[s + SX * SY + 1], v[5]);
                atomicAdd(&acc[s + SX * SY + SX], v[6]);
                atomicAdd(&acc[s + SX * SY + SX + 1], v[7]);
            }
        }
        __syncthreads();
        int tx = t % ntx; int tr = t / ntx; int ty = tr % nty; int tz = tr / nty;
        int x0 = tx * TX, y0 = ty * TY, z0 = tz * TZ;
        for (int j = tid; j < SACC; j += blockDim.x) {
            double val = acc[j];
            if (val != 0.0) {
                acc[j] = 0.0;
                int lx = j % SX; int r = j / SX; int ly = r % SY; int lz = r / SY;
                int gx = x0 + lx; if (gx >= nx) gx -= nx;
                int gy = y0 + ly; if (gy >= ny) gy -= ny;
                int gz = z0 + lz; if (gz >= nz) gz -= nz;
                atomicAdd(&rho[gx + nx * (gy + ny * gz)], val);
            }
        }
        __syncthreads();
        pos = segEnd;
    }
}

static int* g_rank = nullptr;
static int* g_key = nullptr;
static double2* g_pay = nullptr;
static long long g_cap = 0;
static int* g_cnt = nullptr;
static int* g_tstart = nullptr;
static int g_tcap = 0;

extern "C" void deposit(const int32_t* cell, const double* fx, const double* fy, const double* fz,
                        const double* q, double* rho, long long npart, long long nx, long long ny,
                        long long nz) {
    int NP = (int)npart, NX = (int)nx, NY = (int)ny, NZ = (int)nz;
    int ncell = NX * NY * NZ;
    cudaMemsetAsync(rho, 0, (size_t)ncell * sizeof(double), 0);
    if (NP <= 0) return;

    if (ncell <= 6144) {
        const int threads = 256;
        int smem = ncell * (int)sizeof(double);
        int bps = 65536 / (smem + 1024);
        if (bps < 1) bps = 1;
        if (bps > 4) bps = 4;
        int grid = (NP + threads - 1) / threads;
        if (grid > 40 * bps) grid = 40 * bps;
        depC<<<grid, threads, smem>>>(cell, fx, fy, fz, q, rho, NP, NX, NY, NZ, ncell);
        return;
    }

    if (NP < (1 << 18)) {
        const int threads = 256;
        depA<<<(NP + threads - 1) / threads, threads>>>(cell, fx, fy, fz, q, rho, NP, NX, NY, NZ);
        return;
    }

    // Path B
    int ntx = (NX + TX - 1) / TX, nty = (NY + TY - 1) / TY, ntz = (NZ + TZ - 1) / TZ;
    int ntiles = ntx * nty * ntz;
    if (g_cap < npart) {
        if (g_rank) cudaFree(g_rank);
        if (g_key) cudaFree(g_key);
        if (g_pay) cudaFree(g_pay);
        long long cap = npart < 4194304LL ? 4194304LL : npart;
        cudaMalloc(&g_rank, cap * sizeof(int));
        cudaMalloc(&g_key, cap * sizeof(int));
        cudaMalloc(&g_pay, cap * 2 * sizeof(double2));
        g_cap = cap;
    }
    if (g_tcap < ntiles + 1) {
        if (g_cnt) cudaFree(g_cnt);
        if (g_tstart) cudaFree(g_tstart);
        int cap = ntiles + 1 < 8192 ? 8192 : ntiles + 1;
        cudaMalloc(&g_cnt, cap * sizeof(int));
        cudaMalloc(&g_tstart, cap * sizeof(int));
        g_tcap = cap;
    }
    cudaMemsetAsync(g_cnt, 0, (size_t)ntiles * sizeof(int), 0);
    const int threads = 256;
    int gridP = (NP + threads - 1) / threads;
    binCount<<<gridP, threads>>>(cell, NP, NX, NY, ntx, nty, g_cnt, g_rank);
    scanTiles<<<1, 1024>>>(g_cnt, g_tstart, ntiles);
    binScatter<<<gridP, threads>>>(cell, fx, fy, fz, q, g_rank, g_tstart, g_key, g_pay, NP, NX, NY,
                                   ntx, nty);
    const int CH = 2048;
    int gridD = (NP + CH - 1) / CH;
    depB<<<gridD, 256>>>(g_key, g_pay, g_tstart, rho, NP, NX, NY, NZ, ntx, nty, CH);
}
