#include <cstdint>

// Solve one unknown, then remove it from every later row.
__global__ void copy_vector(const double *b, double *r, int64_t ni) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ni) return;
    r[i] = b[i];
}

__global__ void solve_row(const double *L, const double *r, double *x, int64_t j, int64_t N) {
    x[j] = r[j] / L[j * N + j];
}

__global__ void eliminate(const double *L, double *r, const double *x, int64_t j, int64_t N, int64_t nc) {
    const int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nc) return;
    const int64_t i = j + 1 + c;
    r[i] = r[i] - L[i * N + j] * x[j];
}

extern "C" void trisolv_fp64(const double *__restrict__ L, const double *__restrict__ b, double *__restrict__ x, const int64_t N, uint8_t *__restrict__ workspace, const int64_t workspace_size) {
    double *r;
    cudaMalloc(&r, N * sizeof(double));
    copy_vector<<<(N + 255) / 256, 256>>>(b, r, N);
    for (int64_t j = 0; j < N; j++) {
        solve_row<<<1, 1>>>(L, r, x, j, N);
        if (j + 1 < N) {
            eliminate<<<(N - j - 1 + 255) / 256, 256>>>(L, r, x, j, N, N - j - 1);
        }
    }
    cudaFree(r);
}
