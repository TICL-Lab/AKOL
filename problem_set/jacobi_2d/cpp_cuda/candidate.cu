#include <cstdint>

// One thread per interior cell, one launch per sweep.
__global__ void sweep(const double *A, double *B, int64_t N, int64_t ni, int64_t nj) {
    const int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= ni || j >= nj) return;
    const int64_t p = (i + 1) * N + j + 1;
    B[p] = 0.2 * (A[p] + A[p - 1] + A[p + 1] + A[p + N] + A[p - N]);
}

extern "C" void jacobi_2d_fp64(double *__restrict__ A, double *__restrict__ B, const int64_t N, const int64_t TSTEPS, uint8_t *__restrict__ workspace, const int64_t workspace_size) {
    for (int64_t t = 0; t < TSTEPS; t++) {
        sweep<<<dim3((N - 2 + 15) / 16, (N - 2 + 15) / 16), dim3(16, 16)>>>(A, B, N, N - 2, N - 2);
        sweep<<<dim3((N - 2 + 15) / 16, (N - 2 + 15) / 16), dim3(16, 16)>>>(B, A, N, N - 2, N - 2);
    }
}
