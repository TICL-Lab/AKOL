import warp as wp

wp.init()

# One thread per row keeps a sorted list of the columns found so far.
@wp.kernel
def row_bound(A_indices: wp.array(dtype=wp.int64), A_indptr: wp.array(dtype=wp.int64), B_indptr: wp.array(dtype=wp.int64), bound: wp.array(dtype=wp.int64), N: wp.int32):
    i = wp.tid()
    n = int(0)
    for p in range(wp.int32(A_indptr[i]), wp.int32(A_indptr[i + 1])):
        j = wp.int32(A_indices[p])
        n = n + wp.int32(B_indptr[j + 1]) - wp.int32(B_indptr[j])
    bound[i] = wp.int64(wp.where(n < N, n, N))

@wp.kernel
def running_sum(counts: wp.array(dtype=wp.int64), starts: wp.array(dtype=wp.int64), M: wp.int32):
    total = int(0)
    starts[0] = wp.int64(0)
    for i in range(M):
        total = total + wp.int32(counts[i])
        starts[i + 1] = wp.int64(total)

@wp.kernel
def row_columns(A_indices: wp.array(dtype=wp.int64), A_indptr: wp.array(dtype=wp.int64), B_indices: wp.array(dtype=wp.int64), B_indptr: wp.array(dtype=wp.int64), starts: wp.array(dtype=wp.int64), found: wp.array(dtype=wp.int64), counts: wp.array(dtype=wp.int64)):
    i = wp.tid()
    base = wp.int32(starts[i])
    n = int(0)
    for p in range(wp.int32(A_indptr[i]), wp.int32(A_indptr[i + 1])):
        j = wp.int32(A_indices[p])
        for q in range(wp.int32(B_indptr[j]), wp.int32(B_indptr[j + 1])):
            c = wp.int32(B_indices[q])
            lo = int(0)
            hi = int(n)
            for probe in range(32):
                if lo < hi:
                    mid = (lo + hi) // 2
                    if wp.int32(found[base + mid]) < c:
                        lo = mid + 1
                    else:
                        hi = mid
            fresh = int(1)
            if lo < n:
                if wp.int32(found[base + lo]) == c:
                    fresh = 0
            if fresh == 1:
                for m in range(n - lo):
                    found[base + n - m] = wp.int64(wp.int32(found[base + n - m - 1]))
                found[base + lo] = wp.int64(c)
                n = n + 1
    counts[i] = wp.int64(n)

@wp.kernel
def copy_row(found: wp.array(dtype=wp.int64), starts: wp.array(dtype=wp.int64), C_indptr: wp.array(dtype=wp.int64), C_indices: wp.array(dtype=wp.int64)):
    i = wp.tid()
    first = wp.int32(C_indptr[i])
    for p in range(wp.int32(C_indptr[i + 1]) - first):
        C_indices[first + p] = wp.int64(wp.int32(found[wp.int32(starts[i]) + p]))

def spgemm_hash(A_indices, A_indptr, B_indices, B_indptr, N, M, C_indices, C_indptr):
    nnz_C_cap = C_indices.size
    A_indices = wp.array(ptr=A_indices.data.ptr, shape=A_indices.size, dtype=wp.int64, device="cuda:0")
    A_indptr = wp.array(ptr=A_indptr.data.ptr, shape=A_indptr.size, dtype=wp.int64, device="cuda:0")
    B_indices = wp.array(ptr=B_indices.data.ptr, shape=B_indices.size, dtype=wp.int64, device="cuda:0")
    B_indptr = wp.array(ptr=B_indptr.data.ptr, shape=B_indptr.size, dtype=wp.int64, device="cuda:0")
    C_indices = wp.array(ptr=C_indices.data.ptr, shape=C_indices.size, dtype=wp.int64, device="cuda:0")
    C_indptr = wp.array(ptr=C_indptr.data.ptr, shape=C_indptr.size, dtype=wp.int64, device="cuda:0")
    counts = wp.empty(M, dtype=wp.int64, device="cuda:0")
    starts = wp.empty(M + 1, dtype=wp.int64, device="cuda:0")
    found = wp.empty(nnz_C_cap, dtype=wp.int64, device="cuda:0")
    wp.launch(row_bound, dim=M, inputs=[A_indices, A_indptr, B_indptr, counts, N], device="cuda:0")
    wp.launch(running_sum, dim=1, inputs=[counts, starts, M], device="cuda:0")
    wp.launch(row_columns, dim=M, inputs=[A_indices, A_indptr, B_indices, B_indptr, starts, found, counts], device="cuda:0")
    wp.launch(running_sum, dim=1, inputs=[counts, C_indptr, M], device="cuda:0")
    wp.launch(copy_row, dim=M, inputs=[found, starts, C_indptr, C_indices], device="cuda:0")
