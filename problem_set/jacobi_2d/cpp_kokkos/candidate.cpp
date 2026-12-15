#include <Kokkos_Core.hpp>
#include <cstdint>

// One thread per interior cell, one launch per sweep.
static void sweep(const double *A, double *B, int64_t N, int64_t ni, int64_t nj) {
    Kokkos::parallel_for("sweep", Kokkos::MDRangePolicy<Kokkos::Cuda, Kokkos::Rank<2>>({0, 0}, {ni, nj}), KOKKOS_LAMBDA(const int64_t i, const int64_t j) {
        const int64_t p = (i + 1) * N + j + 1;
        B[p] = 0.2 * (A[p] + A[p - 1] + A[p + 1] + A[p + N] + A[p - N]);
    });
}

extern "C" void jacobi_2d_fp64(double *__restrict__ A, double *__restrict__ B, const int64_t N, const int64_t TSTEPS, uint8_t *__restrict__ workspace, const int64_t workspace_size) {
    for (int64_t t = 0; t < TSTEPS; t++) {
        sweep(A, B, N, N - 2, N - 2);
        sweep(B, A, N, N - 2, N - 2);
    }
}
