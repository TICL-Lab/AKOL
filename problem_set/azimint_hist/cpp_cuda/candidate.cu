#include <cstdint>

// Split the points into CHUNKS pieces; each thread handles one piece, then the pieces are combined.
__global__ void chunk_range(const double *radius, double *ends, int64_t size, int64_t N, int64_t nc) {
    const int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nc) return;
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
}

__global__ void full_range(const double *ends, double *limits, int64_t CHUNKS) {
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
}

__global__ void chunk_histogram(const double *data, const double *radius, const double *limits, double *sums, double *counts, int64_t size, int64_t N, int64_t npt, int64_t nc) {
    const int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nc) return;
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
}

__global__ void combine(const double *sums, const double *counts, double *out, int64_t CHUNKS, int64_t npt, int64_t nb) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    double s = 0.0;
    double n = 0.0;
    for (int64_t c = 0; c < CHUNKS; c++) {
        s = s + sums[c * npt + b];
        n = n + counts[c * npt + b];
    }
    out[b] = s / n;
}

extern "C" void azimint_hist_fp64(const double *__restrict__ data, double *__restrict__ out, const double *__restrict__ radius, const int64_t N, const int64_t npt, uint8_t *__restrict__ workspace, const int64_t workspace_size) {
    const int64_t CHUNKS = 4096;
    const int64_t size = (N + CHUNKS - 1) / CHUNKS;
    double *ends;
    cudaMalloc(&ends, 2 * CHUNKS * sizeof(double));
    double *limits;
    cudaMalloc(&limits, 2 * sizeof(double));
    double *sums;
    cudaMalloc(&sums, CHUNKS * npt * sizeof(double));
    double *counts;
    cudaMalloc(&counts, CHUNKS * npt * sizeof(double));
    chunk_range<<<(CHUNKS + 255) / 256, 256>>>(radius, ends, size, N, CHUNKS);
    full_range<<<1, 1>>>(ends, limits, CHUNKS);
    chunk_histogram<<<(CHUNKS + 255) / 256, 256>>>(data, radius, limits, sums, counts, size, N, npt, CHUNKS);
    combine<<<(npt + 255) / 256, 256>>>(sums, counts, out, CHUNKS, npt, npt);
    cudaFree(ends);
    cudaFree(limits);
    cudaFree(sums);
    cudaFree(counts);
}
