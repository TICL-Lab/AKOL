#include <Kokkos_Core.hpp>
#include <cstdint>

// One launch per line of the definition.
static void rank_two_update(double *A, const double *u1, const double *u2, const double *v1, const double *v2, int64_t N, int64_t ni, int64_t nj) {
    Kokkos::parallel_for("rank_two_update", Kokkos::MDRangePolicy<Kokkos::Cuda, Kokkos::Rank<2>>({0, 0}, {ni, nj}), KOKKOS_LAMBDA(const int64_t i, const int64_t j) {
        A[i * N + j] = A[i * N + j] + u1[i] * v1[j] + u2[i] * v2[j];
    });
}

static void transposed_product(const double *A, double *x, const double *y, const double *z, int64_t N, double beta, int64_t ni) {
    Kokkos::parallel_for("transposed_product", Kokkos::RangePolicy<Kokkos::Cuda>(0, ni), KOKKOS_LAMBDA(const int64_t i) {
        double s = 0.0;
        for (int64_t j = 0; j < N; j++) {
            s = s + A[j * N + i] * y[j];
        }
        x[i] = x[i] + beta * s + z[i];
    });
}

static void product(const double *A, double *w, const double *x, int64_t N, double alpha, int64_t ni) {
    Kokkos::parallel_for("product", Kokkos::RangePolicy<Kokkos::Cuda>(0, ni), KOKKOS_LAMBDA(const int64_t i) {
        double s = 0.0;
        for (int64_t j = 0; j < N; j++) {
            s = s + A[i * N + j] * x[j];
        }
        w[i] = w[i] + alpha * s;
    });
}

extern "C" void gemver_fp64(double *__restrict__ A, const double *__restrict__ u1, const double *__restrict__ u2, const double *__restrict__ v1, const double *__restrict__ v2, double *__restrict__ w, double *__restrict__ x, const double *__restrict__ y, const double *__restrict__ z, const int64_t N, const double alpha, const double beta, uint8_t *__restrict__ workspace, const int64_t workspace_size) {
    rank_two_update(A, u1, u2, v1, v2, N, N, N);
    transposed_product(A, x, y, z, N, beta, N);
    product(A, w, x, N, alpha, N);
}
