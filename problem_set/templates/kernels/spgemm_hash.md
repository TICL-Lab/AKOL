title: a sparse boolean matrix product
args: A_indices:i64*, A_indptr:i64*, B_indices:i64*, B_indptr:i64*, C_indices:i64*, C_indptr:i64*, M:i64, K:i64, N:i64, nnz_A:i64, nnz_B:i64, nnz_C_cap:i64
symbol: spgemm_hash_csr_fp64
pyname: spgemm_hash
pyargs: A_indices A_indptr B_indices B_indptr N M C_indices C_indptr
derive: K=B_indptr.size-1 nnz_A=A_indices.size nnz_B=B_indices.size nnz_C_cap=C_indices.size
outputs: C_indices C_indptr
tolerance: All outputs are integers and must match exactly.
precision: Narrower integers inside the kernel are allowed if the result stays exact for every allowed input. The outputs stay Int64.
forbidden: This covers cuSPARSE, its Julia wrappers, PyTorch sparse products, and library scans, sorts and hash tables. Built-in operations that run inside your own kernel are allowed.
---
Compute the pattern of `C = A * B`, where `A` is M x K, `B` is K x N, and both are in CSR form without values:

    column c is in row i of C  when some column j is in row i of A and c is in row j of B

- Row `i` of `A` is `A_indices[A_indptr[i] .. A_indptr[i+1]-1]`, and the same for `B`. No row repeats a column. The inputs must not change.
- Write `C` in CSR form. Within each row, columns must be distinct and ascending. `C_indptr` has M+1 entries and starts at 0.
- `C_indices` has room for `nnz_C_cap` entries, which is always enough. Entries after the last one used must keep their input value, -1.
- For each row of `A`, the rows of `B` it selects hold at most 4096 entries in total, counting repeats. Rows can be empty, and their columns can be scattered, banded or clustered.

**Maximum size:** M = K = N = 262144, with 3670016 entries in A and 4194304 in B.
