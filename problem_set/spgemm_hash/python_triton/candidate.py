import torch
import triton
import triton.language as tl

# One thread per row keeps a sorted list of the columns found so far.
@triton.jit
def row_bound(A_indices, A_indptr, B_indptr, bound, N: tl.int64):
    i = tl.program_id(0).to(tl.int64)
    n = tl.zeros((), dtype=tl.int64)
    for p in range(tl.load(A_indptr + i), tl.load(A_indptr + i + 1)):
        j = tl.load(A_indices + p)
        n = n + tl.load(B_indptr + j + 1) - tl.load(B_indptr + j)
    tl.store(bound + i, tl.where(n < N, n, N))

@triton.jit
def running_sum(counts, starts, M: tl.int64):
    total = tl.zeros((), dtype=tl.int64)
    tl.store(starts, 0)
    for i in range(M):
        total = total + tl.load(counts + i)
        tl.store(starts + i + 1, total)

@triton.jit
def row_columns(A_indices, A_indptr, B_indices, B_indptr, starts, found, counts):
    i = tl.program_id(0).to(tl.int64)
    base = tl.load(starts + i)
    n = tl.zeros((), dtype=tl.int64)
    for p in range(tl.load(A_indptr + i), tl.load(A_indptr + i + 1)):
        j = tl.load(A_indices + p)
        for q in range(tl.load(B_indptr + j), tl.load(B_indptr + j + 1)):
            c = tl.load(B_indices + q)
            lo = tl.zeros((), dtype=tl.int64)
            hi = n
            for probe in range(32):
                if lo < hi:
                    mid = (lo + hi) // 2
                    if tl.load(found + base + mid) < c:
                        lo = mid + 1
                    else:
                        hi = mid
            fresh = tl.full((), 1, tl.int64)
            if lo < n:
                if tl.load(found + base + lo) == c:
                    fresh = tl.zeros((), dtype=tl.int64)
            if fresh == 1:
                for m in range(n - lo):
                    tl.store(found + base + n - m, tl.load(found + base + n - m - 1))
                tl.store(found + base + lo, c)
                n = n + 1
    tl.store(counts + i, n)

@triton.jit
def copy_row(found, starts, C_indptr, C_indices):
    i = tl.program_id(0).to(tl.int64)
    first = tl.load(C_indptr + i)
    for p in range(tl.load(C_indptr + i + 1) - first):
        tl.store(C_indices + first + p, tl.load(found + tl.load(starts + i) + p))

def spgemm_hash(A_indices, A_indptr, B_indices, B_indptr, N, M, C_indices, C_indptr):
    nnz_C_cap = C_indices.size
    A_indices, A_indptr, B_indices, B_indptr, C_indices, C_indptr = (torch.as_tensor(x) for x in (A_indices, A_indptr, B_indices, B_indptr, C_indices, C_indptr))
    counts = torch.empty(M, dtype=torch.int64, device="cuda")
    starts = torch.empty(M + 1, dtype=torch.int64, device="cuda")
    found = torch.empty(nnz_C_cap, dtype=torch.int64, device="cuda")
    row_bound[(M,)](A_indices, A_indptr, B_indptr, counts, N, num_warps=1, num_stages=1)
    running_sum[(1,)](counts, starts, M, num_warps=1, num_stages=1)
    row_columns[(M,)](A_indices, A_indptr, B_indices, B_indptr, starts, found, counts, num_warps=1, num_stages=1)
    running_sum[(1,)](counts, C_indptr, M, num_warps=1, num_stages=1)
    copy_row[(M,)](found, starts, C_indptr, C_indices, num_warps=1, num_stages=1)
