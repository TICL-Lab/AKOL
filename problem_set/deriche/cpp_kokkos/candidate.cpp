#include <Kokkos_Core.hpp>
#include <cstdint>

// One thread per image line, first along j and then along i. Lines start `across` apart, pixels `along` apart.
static void filter_line(const double *src, double *dst, int64_t length, int64_t across, int64_t along, double a1, double a2, double a3, double a4, double b1, double b2, int64_t ni) {
    Kokkos::parallel_for("filter_line", Kokkos::RangePolicy<Kokkos::Cuda>(0, ni), KOKKOS_LAMBDA(const int64_t i) {
        double x1 = 0.0;
        double y1 = 0.0;
        double y2 = 0.0;
        for (int64_t p = 0; p < length; p++) {
            const double x0 = src[i * across + p * along];
            const double y0 = a1 * x0 + a2 * x1 + b1 * y1 + b2 * y2;
            dst[i * across + p * along] = y0;
            x1 = x0;
            y2 = y1;
            y1 = y0;
        }
        double r1 = 0.0;
        double r2 = 0.0;
        double s1 = 0.0;
        double s2 = 0.0;
        for (int64_t m = 0; m < length; m++) {
            const int64_t q = i * across + (length - 1 - m) * along;
            const double s0 = a3 * r1 + a4 * r2 + b1 * s1 + b2 * s2;
            dst[q] = dst[q] + s0;
            r2 = r1;
            r1 = src[q];
            s2 = s1;
            s1 = s0;
        }
    });
}

extern "C" void deriche_fp64(const double *__restrict__ imgIn, double *__restrict__ imgOut, const int64_t H, const int64_t W, const double alpha, uint8_t *__restrict__ workspace, const int64_t workspace_size) {
    const double e = Kokkos::exp(-alpha);
    const double k = (1.0 - e) * (1.0 - e) / (1.0 + 2.0 * alpha * e - Kokkos::exp(2.0 * alpha));
    const double a2 = k * e * (alpha - 1.0);
    const double a3 = k * e * (alpha + 1.0);
    const double a4 = (-k) * Kokkos::exp((-2.0) * alpha);
    const double b1 = Kokkos::pow(2.0, -alpha);
    const double b2 = -Kokkos::exp((-2.0) * alpha);
    double *t = (double *)Kokkos::kokkos_malloc<Kokkos::CudaSpace>(W * H * sizeof(double));
    filter_line(imgIn, t, H, H, 1, k, a2, a3, a4, b1, b2, W);
    filter_line(t, imgOut, W, 1, H, k, a2, a3, a4, b1, b2, H);
    Kokkos::fence();
    Kokkos::kokkos_free<Kokkos::CudaSpace>(t);
}
