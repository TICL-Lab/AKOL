#include <Kokkos_Core.hpp>
#include <cstdint>
using In = Kokkos::View<const double **, Kokkos::LayoutRight, Kokkos::CudaSpace, Kokkos::MemoryUnmanaged>;
using Out = Kokkos::View<double **, Kokkos::LayoutRight, Kokkos::CudaSpace, Kokkos::MemoryUnmanaged>;
// One iteration per element of C.
extern "C" void gemm_fp64(const double *__restrict__ A, const double *__restrict__ B, double *__restrict__ C, const int64_t NI, const int64_t NJ, const int64_t NK,
                          const double alpha, const double beta, uint8_t *__restrict__ workspace, const int64_t workspace_size) {
    In a(A, NI, NK), b(B, NK, NJ);
    Out c(C, NI, NJ);
    Kokkos::parallel_for("gemm", Kokkos::MDRangePolicy<Kokkos::Cuda, Kokkos::Rank<2>>({0, 0}, {NI, NJ}), KOKKOS_LAMBDA(const int64_t i, const int64_t j) {
        double s = 0;
        for (int64_t k = 0; k < NK; k++) s += a(i, k) * b(k, j);
        c(i, j) = beta * c(i, j) + alpha * s;
    });
}
