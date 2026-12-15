#include <Kokkos_Core.hpp>
#include <cstdint>

// One launch per diagonal, j = i + d.
static void diagonal(const int32_t *seq, int32_t *table, int64_t d, int64_t N, int64_t complement_sum, int64_t bonus, int64_t ni) {
    Kokkos::parallel_for("diagonal", Kokkos::RangePolicy<Kokkos::Cuda>(0, ni), KOKKOS_LAMBDA(const int64_t i) {
        const int64_t j = i + d;
        const int64_t pair = (int64_t)seq[i] + (int64_t)seq[j];
        const int32_t gain = (int32_t)(pair == complement_sum ? bonus : 0);
        int32_t best = Kokkos::max(table[i * N + j], table[i * N + j - 1]);
        best = Kokkos::max(best, table[(i + 1) * N + j]);
        best = Kokkos::max(best, table[(i + 1) * N + j - 1] + gain);
        for (int64_t m = 1; m < d; m++) {
            best = Kokkos::max(best, table[i * N + i + m] + table[(i + m + 1) * N + j]);
        }
        table[i * N + j] = best;
    });
}

extern "C" void nussinov_fp64(const int32_t *__restrict__ seq, int32_t *__restrict__ table, const int64_t N, const int64_t complement_sum, const int64_t pair_bonus, uint8_t *__restrict__ workspace, const int64_t workspace_size) {
    if (1 < N) {
        diagonal(seq, table, 1, N, complement_sum, 0, N - 1);
    }
    for (int64_t d = 2; d < N; d++) {
        diagonal(seq, table, d, N, complement_sum, pair_bonus, N - d);
    }
}
