#include <cstdint>

// One launch per diagonal, j = i + d.
__global__ void diagonal(const int32_t *seq, int32_t *table, int64_t d, int64_t N, int64_t complement_sum, int64_t bonus, int64_t ni) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ni) return;
    const int64_t j = i + d;
    const int64_t pair = (int64_t)seq[i] + (int64_t)seq[j];
    const int32_t gain = (int32_t)(pair == complement_sum ? bonus : 0);
    int32_t best = max(table[i * N + j], table[i * N + j - 1]);
    best = max(best, table[(i + 1) * N + j]);
    best = max(best, table[(i + 1) * N + j - 1] + gain);
    for (int64_t m = 1; m < d; m++) {
        best = max(best, table[i * N + i + m] + table[(i + m + 1) * N + j]);
    }
    table[i * N + j] = best;
}

extern "C" void nussinov_fp64(const int32_t *__restrict__ seq, int32_t *__restrict__ table, const int64_t N, const int64_t complement_sum, const int64_t pair_bonus, uint8_t *__restrict__ workspace, const int64_t workspace_size) {
    if (1 < N) {
        diagonal<<<(N - 1 + 255) / 256, 256>>>(seq, table, 1, N, complement_sum, 0, N - 1);
    }
    for (int64_t d = 2; d < N; d++) {
        diagonal<<<(N - d + 255) / 256, 256>>>(seq, table, d, N, complement_sum, pair_bonus, N - d);
    }
}
