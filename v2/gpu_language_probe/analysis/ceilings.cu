// Measured ceilings for a roofline of the probe's two tasks on the judge GPU.
// One JSON line per measurement. Each test is warmed once, then timed with CUDA events.
//   dram_copy      : read+write bandwidth, 512 MiB each way             -> bytes/s
//   l2_read        : repeated reads of a 2 MiB buffer (T4 L2 = 4 MiB)    -> bytes/s
//   fp64_fma       : independent FMA chains in registers                 -> flop/s (FMA = 2)
//   atomic_*       : double atomicAdd throughput                         -> atomics/s
//                    random over 24 MiB (P6 'uniform'-like), random over 512 KiB (L2-resident),
//                    warp-same-address (all 32 lanes one cell), shared memory (block-local bins)
//   chase_l2/dram  : dependent-load latency, one thread, random cycle     -> s per load
//   handoff        : flag ping-pong between two blocks (store, fence, spin) -> s per handoff
//   launch         : back-to-back empty kernel launches                   -> s per launch
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  printf("{\"error\":\"%s\",\"line\":%d}\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)

static cudaEvent_t e0, e1;
static void tic() { CK(cudaEventRecord(e0)); }
static double toc() { CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
  float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); return ms * 1e-3; }
static void out(const char* name, const char* unit, double v, double secs) {
  printf("{\"test\":\"%s\",\"%s\":%.6g,\"seconds\":%.6g}\n", name, unit, v, secs); fflush(stdout); }

__global__ void k_copy(const double2* __restrict__ a, double2* __restrict__ b, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) b[i] = a[i];
}
__global__ void k_l2(const double2* __restrict__ a, size_t n, int iters, double* sink) {
  double s = 0;
  for (int it = 0; it < iters; ++it)
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
      double2 v = __ldcg(&a[i]); s += v.x + v.y; }
  if (s == 12345.678) *sink = s;
}
__global__ void k_fma(int iters, double* sink) {
  double a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
  const double m = 0.999999, c = 1e-7;
  for (int i = 0; i < iters; ++i) {
    a0 = fma(a0, m, c); a1 = fma(a1, m, c); a2 = fma(a2, m, c); a3 = fma(a3, m, c);
    a4 = fma(a4, m, c); a5 = fma(a5, m, c); a6 = fma(a6, m, c); a7 = fma(a7, m, c); }
  double s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
  if (s == 12345.678) *sink = s;
}
__device__ __forceinline__ uint32_t hash32(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
// mode 0: random index in [0, ncell); mode 1: all lanes of a warp hit one random cell
__global__ void k_atomic(double* rho, uint32_t ncell, size_t nops, int mode) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < nops; i += (size_t)gridDim.x * blockDim.x) {
    uint32_t key = mode == 0 ? (uint32_t)i : (uint32_t)(i >> 5);
    atomicAdd(&rho[hash32(key) % ncell], 1.0);
  }
}
// block-local bins in shared memory (512 doubles = 4 KiB), flushed once per block
__global__ void k_atomic_shared(double* out, size_t nops) {
  __shared__ double bins[512];
  for (int j = threadIdx.x; j < 512; j += blockDim.x) bins[j] = 0;
  __syncthreads();
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < nops; i += (size_t)gridDim.x * blockDim.x)
    atomicAdd(&bins[hash32((uint32_t)i) & 511], 1.0);
  __syncthreads();
  for (int j = threadIdx.x; j < 512; j += blockDim.x) atomicAdd(&out[j], bins[j]);
}
__global__ void k_chase(const uint32_t* __restrict__ nxt, long steps, uint32_t* sink) {
  uint32_t p = 0;
  for (long s = 0; s < steps; ++s) p = __ldcg(&nxt[p]);
  *sink = p;
}
__global__ void k_handoff(volatile int* flag, int rounds, int* err) {
  int me = blockIdx.x;  // block 0 waits for even values, block 1 for odd
  for (int r = 0; r < rounds; ++r) {
    int want = 2 * r + me; long spins = 0;
    while (*flag != want) { if (++spins > 20000000L) { *err = 1; return; } }
    __threadfence();
    *flag = want + 1;
    __threadfence();
  }
}
__global__ void k_empty() {}

int main() {
  CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
  printf("{\"device\":\"%s\",\"sm\":%d%d,\"sms\":%d,\"l2_bytes\":%d,\"clock_khz\":%d,\"mem_clock_khz\":%d,\"bus_bits\":%d}\n",
         pr.name, pr.major, pr.minor, pr.multiProcessorCount, pr.l2CacheSize, pr.clockRate, pr.memoryClockRate, pr.memoryBusWidth);
  int G = pr.multiProcessorCount * 32, B = 256;
  double* sink; CK(cudaMalloc(&sink, 64));

  { size_t bytes = 512ull << 20, n = bytes / 16; double2 *a, *b;
    CK(cudaMalloc(&a, bytes)); CK(cudaMalloc(&b, bytes)); CK(cudaMemset(a, 0, bytes));
    k_copy<<<G, B>>>(a, b, n); CK(cudaDeviceSynchronize());
    tic(); for (int r = 0; r < 5; ++r) k_copy<<<G, B>>>(a, b, n); double t = toc();
    out("dram_copy", "bytes_per_s", 5 * 2.0 * bytes / t, t);
    CK(cudaFree(a)); CK(cudaFree(b)); }

  { size_t bytes = 2ull << 20, n = bytes / 16; int it = 400; double2* a;
    CK(cudaMalloc(&a, bytes)); CK(cudaMemset(a, 0, bytes));
    k_l2<<<G, B>>>(a, n, 2, sink); CK(cudaDeviceSynchronize());
    tic(); k_l2<<<G, B>>>(a, n, it, sink); double t = toc();
    out("l2_read", "bytes_per_s", (double)it * bytes / t, t);
    CK(cudaFree(a)); }

  { int it = 20000; k_fma<<<G, B>>>(100, sink); CK(cudaDeviceSynchronize());
    tic(); k_fma<<<G, B>>>(it, sink); double t = toc();
    out("fp64_fma", "flop_per_s", 2.0 * 8 * it * (double)G * B / t, t); }

  { const uint32_t big = 3u << 20, small = 64u << 10; size_t nops = 25ull << 20; double* rho;
    CK(cudaMalloc(&rho, big * sizeof(double))); CK(cudaMemset(rho, 0, big * sizeof(double)));
    struct { const char* name; uint32_t ncell; int mode; } cs[] = {
      {"atomic_random_24MiB", big, 0}, {"atomic_random_512KiB", small, 0}, {"atomic_warp_same_cell", big, 1}};
    for (auto& c : cs) {
      k_atomic<<<G, B>>>(rho, c.ncell, nops / 8, c.mode); CK(cudaDeviceSynchronize());
      tic(); k_atomic<<<G, B>>>(rho, c.ncell, nops, c.mode); double t = toc();
      out(c.name, "atomics_per_s", nops / t, t); }
    k_atomic_shared<<<G, B>>>(rho, nops / 8); CK(cudaDeviceSynchronize());
    tic(); k_atomic_shared<<<G, B>>>(rho, nops); double t = toc();
    out("atomic_shared_bins", "atomics_per_s", nops / t, t);
    CK(cudaFree(rho)); }

  { struct { const char* name; size_t n; long steps; } cs[] = {
      {"chase_l2_1MiB", (1u << 20) / 4, 1000000}, {"chase_dram_256MiB", (256u << 20) / 4, 200000}};
    uint32_t* s32; CK(cudaMalloc(&s32, 64));
    for (auto& c : cs) {
      std::vector<uint32_t> nx(c.n); for (size_t i = 0; i < c.n; ++i) nx[i] = (uint32_t)i;
      srand(7); for (size_t i = c.n - 1; i > 0; --i) { size_t j = ((size_t)rand() * 65536u + rand()) % i; uint32_t t = nx[i]; nx[i] = nx[j]; nx[j] = t; }  // Sattolo: one cycle
      uint32_t* d; CK(cudaMalloc(&d, c.n * 4)); CK(cudaMemcpy(d, nx.data(), c.n * 4, cudaMemcpyHostToDevice));
      k_chase<<<1, 1>>>(d, 10000, s32); CK(cudaDeviceSynchronize());
      tic(); k_chase<<<1, 1>>>(d, c.steps, s32); double t = toc();
      out(c.name, "seconds_per_load", t / c.steps, t);
      CK(cudaFree(d)); }
    CK(cudaFree(s32)); }

  { int rounds = 20000; int *flag, *err, herr = 0;
    CK(cudaMalloc(&flag, 4)); CK(cudaMalloc(&err, 4));
    CK(cudaMemset(flag, 0, 4)); CK(cudaMemset(err, 0, 4));
    k_handoff<<<2, 1>>>(flag, 200, err); CK(cudaDeviceSynchronize());
    CK(cudaMemset(flag, 0, 4));
    tic(); k_handoff<<<2, 1>>>(flag, rounds, err); double t = toc();
    CK(cudaMemcpy(&herr, err, 4, cudaMemcpyDeviceToHost));
    if (herr) printf("{\"test\":\"handoff\",\"error\":\"spin limit\"}\n");
    else out("handoff", "seconds_per_handoff", t / (2.0 * rounds), t); }

  { int n = 20000; for (int i = 0; i < 100; ++i) k_empty<<<1, 32>>>(); CK(cudaDeviceSynchronize());
    tic(); for (int i = 0; i < n; ++i) k_empty<<<1, 32>>>(); double t = toc();
    out("launch", "seconds_per_launch", t / n, t); }
  CK(cudaGetLastError());
  printf("{\"done\":true}\n");
  return 0;
}
