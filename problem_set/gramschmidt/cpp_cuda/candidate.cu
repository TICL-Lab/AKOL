#include <cstdint>

// Four launches per column.
__global__ void column_norm(const double *A, double *R, int64_t k, int64_t M, int64_t N) {
    double s = 0.0;
    for (int64_t i = 0; i < M; i++) {
        const double a = A[i * N + k];
        s = s + a * a;
    }
    R[k * N + k] = sqrt(s);
}

__global__ void scale_column(const double *A, double *Q, const double *R, int64_t k, int64_t N, int64_t ni) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ni) return;
    Q[i * N + k] = A[i * N + k] / R[k * N + k];
}

__global__ void project(const double *A, const double *Q, double *R, int64_t k, int64_t M, int64_t N, int64_t nc) {
    const int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nc) return;
    const int64_t j = k + 1 + c;
    double s = 0.0;
    for (int64_t i = 0; i < M; i++) {
        s = s + Q[i * N + k] * A[i * N + j];
    }
    R[k * N + j] = s;
}

__global__ void subtract(double *A, const double *Q, const double *R, int64_t k, int64_t N, int64_t ni, int64_t nc) {
    const int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= ni || c >= nc) return;
    const int64_t j = k + 1 + c;
    A[i * N + j] = A[i * N + j] - Q[i * N + k] * R[k * N + j];
}

extern "C" void gramschmidt_fp64(double *__restrict__ A, double *__restrict__ Q, double *__restrict__ R, const int64_t M, const int64_t N, uint8_t *__restrict__ workspace, const int64_t workspace_size) {
    for (int64_t k = 0; k < N; k++) {
        column_norm<<<1, 1>>>(A, R, k, M, N);
        scale_column<<<(M + 255) / 256, 256>>>(A, Q, R, k, N, M);
        if (k + 1 < N) {
            project<<<(N - k - 1 + 255) / 256, 256>>>(A, Q, R, k, M, N, N - k - 1);
            subtract<<<dim3((N - k - 1 + 15) / 16, (M + 15) / 16), dim3(16, 16)>>>(A, Q, R, k, N, M, N - k - 1);
        }
    }
}
