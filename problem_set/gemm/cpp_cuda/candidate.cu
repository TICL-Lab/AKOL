#include <cstdint>
// One thread per element of C.
__global__ void gemm_kernel(const double *A, const double *B, double *C, int64_t NI, int64_t NJ, int64_t NK, double alpha, double beta) {
    int64_t i = (int64_t)blockIdx.y * blockDim.y + threadIdx.y, j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NI || j >= NJ) return;
    double s = 0;
    for (int64_t k = 0; k < NK; k++) s += A[i * NK + k] * B[k * NJ + j];
    C[i * NJ + j] = beta * C[i * NJ + j] + alpha * s;
}
extern "C" void gemm_fp64(const double *__restrict__ A, const double *__restrict__ B, double *__restrict__ C, const int64_t NI, const int64_t NJ, const int64_t NK,
                          const double alpha, const double beta, uint8_t *__restrict__ workspace, const int64_t workspace_size) {
    dim3 block(16, 16), grid((NJ + 15) / 16, (NI + 15) / 16);
    gemm_kernel<<<grid, block>>>(A, B, C, NI, NJ, NK, alpha, beta);
}
