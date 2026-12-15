#include <Kokkos_Core.hpp>
#include <cstdint>

// Four launches per column.
static void column_norm(const double *A, double *R, int64_t k, int64_t M, int64_t N) {
    Kokkos::parallel_for("column_norm", Kokkos::RangePolicy<Kokkos::Cuda>(0, 1), KOKKOS_LAMBDA(const int64_t) {
        double s = 0.0;
        for (int64_t i = 0; i < M; i++) {
            const double a = A[i * N + k];
            s = s + a * a;
        }
        R[k * N + k] = Kokkos::sqrt(s);
    });
}

static void scale_column(const double *A, double *Q, const double *R, int64_t k, int64_t N, int64_t ni) {
    Kokkos::parallel_for("scale_column", Kokkos::RangePolicy<Kokkos::Cuda>(0, ni), KOKKOS_LAMBDA(const int64_t i) {
        Q[i * N + k] = A[i * N + k] / R[k * N + k];
    });
}

static void project(const double *A, const double *Q, double *R, int64_t k, int64_t M, int64_t N, int64_t nc) {
    Kokkos::parallel_for("project", Kokkos::RangePolicy<Kokkos::Cuda>(0, nc), KOKKOS_LAMBDA(const int64_t c) {
        const int64_t j = k + 1 + c;
        double s = 0.0;
        for (int64_t i = 0; i < M; i++) {
            s = s + Q[i * N + k] * A[i * N + j];
        }
        R[k * N + j] = s;
    });
}

static void subtract(double *A, const double *Q, const double *R, int64_t k, int64_t N, int64_t ni, int64_t nc) {
    Kokkos::parallel_for("subtract", Kokkos::MDRangePolicy<Kokkos::Cuda, Kokkos::Rank<2>>({0, 0}, {ni, nc}), KOKKOS_LAMBDA(const int64_t i, const int64_t c) {
        const int64_t j = k + 1 + c;
        A[i * N + j] = A[i * N + j] - Q[i * N + k] * R[k * N + j];
    });
}

extern "C" void gramschmidt_fp64(double *__restrict__ A, double *__restrict__ Q, double *__restrict__ R, const int64_t M, const int64_t N, uint8_t *__restrict__ workspace, const int64_t workspace_size) {
    for (int64_t k = 0; k < N; k++) {
        column_norm(A, R, k, M, N);
        scale_column(A, Q, R, k, N, M);
        if (k + 1 < N) {
            project(A, Q, R, k, M, N, N - k - 1);
            subtract(A, Q, R, k, N, M, N - k - 1);
        }
    }
}
