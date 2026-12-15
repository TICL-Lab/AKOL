#include <cstdint>

// One thread per row keeps a sorted list of the columns found so far.
__global__ void row_bound(const int64_t *A_indices, const int64_t *A_indptr, const int64_t *B_indptr, int64_t *bound, int64_t N, int64_t ni) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ni) return;
    int64_t n = 0;
    for (int64_t p = A_indptr[i]; p < A_indptr[i + 1]; p++) {
        const int64_t j = A_indices[p];
        n = n + B_indptr[j + 1] - B_indptr[j];
    }
    bound[i] = (n < N ? n : N);
}

__global__ void running_sum(const int64_t *counts, int64_t *starts, int64_t M) {
    int64_t total = 0;
    starts[0] = 0;
    for (int64_t i = 0; i < M; i++) {
        total = total + counts[i];
        starts[i + 1] = total;
    }
}

__global__ void row_columns(const int64_t *A_indices, const int64_t *A_indptr, const int64_t *B_indices, const int64_t *B_indptr, const int64_t *starts, int64_t *found, int64_t *counts, int64_t ni) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ni) return;
    const int64_t base = starts[i];
    int64_t n = 0;
    for (int64_t p = A_indptr[i]; p < A_indptr[i + 1]; p++) {
        const int64_t j = A_indices[p];
        for (int64_t q = B_indptr[j]; q < B_indptr[j + 1]; q++) {
            const int64_t c = B_indices[q];
            int64_t lo = 0;
            int64_t hi = n;
            for (int64_t probe = 0; probe < 32; probe++) {
                if (lo < hi) {
                    const int64_t mid = (lo + hi) / 2;
                    if (found[base + mid] < c) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
            }
            int64_t fresh = 1;
            if (lo < n) {
                if (found[base + lo] == c) {
                    fresh = 0;
                }
            }
            if (fresh == 1) {
                for (int64_t m = 0; m < n - lo; m++) {
                    found[base + n - m] = found[base + n - m - 1];
                }
                found[base + lo] = c;
                n = n + 1;
            }
        }
    }
    counts[i] = n;
}

__global__ void copy_row(const int64_t *found, const int64_t *starts, const int64_t *C_indptr, int64_t *C_indices, int64_t ni) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ni) return;
    const int64_t first = C_indptr[i];
    for (int64_t p = 0; p < C_indptr[i + 1] - first; p++) {
        C_indices[first + p] = found[starts[i] + p];
    }
}

extern "C" void spgemm_hash_csr_fp64(const int64_t *__restrict__ A_indices, const int64_t *__restrict__ A_indptr, const int64_t *__restrict__ B_indices, const int64_t *__restrict__ B_indptr, int64_t *__restrict__ C_indices, int64_t *__restrict__ C_indptr, const int64_t K, const int64_t M, const int64_t N, const int64_t nnz_A, const int64_t nnz_B, const int64_t nnz_C_cap, uint8_t *__restrict__ workspace, const int64_t workspace_size) {
    int64_t *counts;
    cudaMalloc(&counts, M * sizeof(int64_t));
    int64_t *starts;
    cudaMalloc(&starts, (M + 1) * sizeof(int64_t));
    int64_t *found;
    cudaMalloc(&found, nnz_C_cap * sizeof(int64_t));
    row_bound<<<(M + 255) / 256, 256>>>(A_indices, A_indptr, B_indptr, counts, N, M);
    running_sum<<<1, 1>>>(counts, starts, M);
    row_columns<<<(M + 255) / 256, 256>>>(A_indices, A_indptr, B_indices, B_indptr, starts, found, counts, M);
    running_sum<<<1, 1>>>(counts, C_indptr, M);
    copy_row<<<(M + 255) / 256, 256>>>(found, starts, C_indptr, C_indices, M);
    cudaFree(counts);
    cudaFree(starts);
    cudaFree(found);
}
