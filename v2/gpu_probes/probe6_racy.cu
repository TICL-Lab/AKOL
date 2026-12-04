// Fact 6 positive controls for compute-sanitizer.
// mode 0: clean kernel. mode 1: shared-memory race (no __syncthreads between write and neighbour read).
// mode 2: out-of-bounds global write (for memcheck).
#include <cstdio>
#include <cstdlib>
__global__ void k(int* out, int mode, int n) {
    __shared__ int s[256];
    int t = threadIdx.x;
    s[t] = t;
    if (mode != 1) __syncthreads();
    int v = s[(t + 1) % 256];  // reads a neighbour's slot: RAW hazard without the barrier
    int idx = (mode == 2) ? t + n : t;
    out[idx] = v;
}
int main(int argc, char** argv) {
    int mode = argc > 1 ? atoi(argv[1]) : 0;
    int* out; cudaMalloc(&out, 256 * sizeof(int));
    k<<<1, 256>>>(out, mode, 1 << 20);
    cudaError_t e = cudaDeviceSynchronize();
    printf("mode %d: %s\n", mode, cudaGetErrorString(e));
    return 0;
}
