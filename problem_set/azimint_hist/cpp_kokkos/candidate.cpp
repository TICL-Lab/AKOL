#include <Kokkos_Core.hpp>
#include <cstdint>

// Split the points into CHUNKS pieces; each thread handles one piece, then the pieces are combined.
static void chunk_range(const double *radius, double *ends, int64_t size, int64_t N, int64_t nc) {
    Kokkos::parallel_for("chunk_range", Kokkos::RangePolicy<Kokkos::Cuda>(0, nc), KOKKOS_LAMBDA(const int64_t c) {
        double lo = radius[0];
        double hi = radius[0];
        const int64_t first = c * size;
        const int64_t last = (first + size < N ? first + size : N);
        for (int64_t p = first; p < last; p++) {
            const double r = radius[p];
            lo = (r < lo ? r : lo);
            hi = (r > hi ? r : hi);
        }
        ends[2 * c] = lo;
        ends[2 * c + 1] = hi;
    });
}

static void full_range(const double *ends, double *limits, int64_t CHUNKS) {
    Kokkos::parallel_for("full_range", Kokkos::RangePolicy<Kokkos::Cuda>(0, 1), KOKKOS_LAMBDA(const int64_t) {
        double lo = ends[0];
        double hi = ends[1];
        for (int64_t c = 1; c < CHUNKS; c++) {
            const double a = ends[2 * c];
            const double b = ends[2 * c + 1];
            lo = (a < lo ? a : lo);
            hi = (b > hi ? b : hi);
        }
        limits[0] = lo;
        limits[1] = hi;
    });
}

static void chunk_histogram(const double *data, const double *radius, const double *limits, double *sums, double *counts, int64_t size, int64_t N, int64_t npt, int64_t nc) {
    Kokkos::parallel_for("chunk_histogram", Kokkos::RangePolicy<Kokkos::Cuda>(0, nc), KOKKOS_LAMBDA(const int64_t c) {
        const double lo = limits[0];
        const double width = (limits[1] - lo) / (double)npt;
        for (int64_t b = 0; b < npt; b++) {
            sums[c * npt + b] = 0.0;
            counts[c * npt + b] = 0.0;
        }
        const int64_t first = c * size;
        const int64_t last = (first + size < N ? first + size : N);
        for (int64_t p = first; p < last; p++) {
            const double r = radius[p];
            const int64_t guess = (int64_t)((r - lo) / width);
            int64_t slot = (guess < npt - 1 ? guess : npt - 1);
            if (r < lo + (double)slot * width) {
                slot = slot - 1;
            }
            if (slot < npt - 1) {
                if (r >= lo + (double)(slot + 1) * width) {
                    slot = slot + 1;
                }
            }
            const int64_t q = c * npt + slot;
            sums[q] = sums[q] + data[p];
            counts[q] = counts[q] + 1.0;
        }
    });
}

static void combine(const double *sums, const double *counts, double *out, int64_t CHUNKS, int64_t npt, int64_t nb) {
    Kokkos::parallel_for("combine", Kokkos::RangePolicy<Kokkos::Cuda>(0, nb), KOKKOS_LAMBDA(const int64_t b) {
        double s = 0.0;
        double n = 0.0;
        for (int64_t c = 0; c < CHUNKS; c++) {
            s = s + sums[c * npt + b];
            n = n + counts[c * npt + b];
        }
        out[b] = s / n;
    });
}

extern "C" void azimint_hist_fp64(const double *__restrict__ data, double *__restrict__ out, const double *__restrict__ radius, const int64_t N, const int64_t npt, uint8_t *__restrict__ workspace, const int64_t workspace_size) {
    const int64_t CHUNKS = 4096;
    const int64_t size = (N + CHUNKS - 1) / CHUNKS;
    double *ends = (double *)Kokkos::kokkos_malloc<Kokkos::CudaSpace>(2 * CHUNKS * sizeof(double));
    double *limits = (double *)Kokkos::kokkos_malloc<Kokkos::CudaSpace>(2 * sizeof(double));
    double *sums = (double *)Kokkos::kokkos_malloc<Kokkos::CudaSpace>(CHUNKS * npt * sizeof(double));
    double *counts = (double *)Kokkos::kokkos_malloc<Kokkos::CudaSpace>(CHUNKS * npt * sizeof(double));
    chunk_range(radius, ends, size, N, CHUNKS);
    full_range(ends, limits, CHUNKS);
    chunk_histogram(data, radius, limits, sums, counts, size, N, npt, CHUNKS);
    combine(sums, counts, out, CHUNKS, npt, npt);
    Kokkos::fence();
    Kokkos::kokkos_free<Kokkos::CudaSpace>(ends);
    Kokkos::kokkos_free<Kokkos::CudaSpace>(limits);
    Kokkos::kokkos_free<Kokkos::CudaSpace>(sums);
    Kokkos::kokkos_free<Kokkos::CudaSpace>(counts);
}
