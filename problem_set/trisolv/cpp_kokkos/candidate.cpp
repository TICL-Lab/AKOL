#include <Kokkos_Core.hpp>
#include <cstdint>

// Solve one unknown, then remove it from every later row.
static void copy_vector(const double *b, double *r, int64_t ni) {
    Kokkos::parallel_for("copy_vector", Kokkos::RangePolicy<Kokkos::Cuda>(0, ni), KOKKOS_LAMBDA(const int64_t i) {
        r[i] = b[i];
    });
}

static void solve_row(const double *L, const double *r, double *x, int64_t j, int64_t N) {
    Kokkos::parallel_for("solve_row", Kokkos::RangePolicy<Kokkos::Cuda>(0, 1), KOKKOS_LAMBDA(const int64_t) {
        x[j] = r[j] / L[j * N + j];
    });
}

static void eliminate(const double *L, double *r, const double *x, int64_t j, int64_t N, int64_t nc) {
    Kokkos::parallel_for("eliminate", Kokkos::RangePolicy<Kokkos::Cuda>(0, nc), KOKKOS_LAMBDA(const int64_t c) {
        const int64_t i = j + 1 + c;
        r[i] = r[i] - L[i * N + j] * x[j];
    });
}

extern "C" void trisolv_fp64(const double *__restrict__ L, const double *__restrict__ b, double *__restrict__ x, const int64_t N, uint8_t *__restrict__ workspace, const int64_t workspace_size) {
    double *r = (double *)Kokkos::kokkos_malloc<Kokkos::CudaSpace>(N * sizeof(double));
    copy_vector(b, r, N);
    for (int64_t j = 0; j < N; j++) {
        solve_row(L, r, x, j, N);
        if (j + 1 < N) {
            eliminate(L, r, x, j, N, N - j - 1);
        }
    }
    Kokkos::fence();
    Kokkos::kokkos_free<Kokkos::CudaSpace>(r);
}
