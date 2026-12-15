using CUDA, KernelAbstractions

# One thread per row keeps a sorted list of the columns found so far.
@kernel function row_bound(@Const(A_indices), @Const(A_indptr), @Const(B_indptr), bound, N)
    i = @index(Global, Linear) - 1
    @inbounds begin
        n = 0
        for p in A_indptr[i + 1]:A_indptr[i + 2]-1
            j = A_indices[p + 1]
            n = n + B_indptr[j + 2] - B_indptr[j + 1]
        end
        bound[i + 1] = ifelse(n < N, n, N)
    end
end

@kernel function running_sum(@Const(counts), starts, M)
    @inbounds begin
        total = 0
        starts[1] = 0
        for i in 0:M-1
            total = total + counts[i + 1]
            starts[i + 2] = total
        end
    end
end

@kernel function row_columns(@Const(A_indices), @Const(A_indptr), @Const(B_indices), @Const(B_indptr), @Const(starts), found, counts)
    i = @index(Global, Linear) - 1
    @inbounds begin
        base = starts[i + 1]
        n = 0
        for p in A_indptr[i + 1]:A_indptr[i + 2]-1
            j = A_indices[p + 1]
            for q in B_indptr[j + 1]:B_indptr[j + 2]-1
                c = B_indices[q + 1]
                lo = 0
                hi = n
                for probe in 0:32-1
                    if lo < hi
                        mid = (lo + hi) ÷ 2
                        if found[base + mid + 1] < c
                            lo = mid + 1
                        else
                            hi = mid
                        end
                    end
                end
                fresh = 1
                if lo < n
                    if found[base + lo + 1] == c
                        fresh = 0
                    end
                end
                if fresh == 1
                    for m in 0:n - lo-1
                        found[base + n - m + 1] = found[base + n - m]
                    end
                    found[base + lo + 1] = c
                    n = n + 1
                end
            end
        end
        counts[i + 1] = n
    end
end

@kernel function copy_row(@Const(found), @Const(starts), @Const(C_indptr), C_indices)
    i = @index(Global, Linear) - 1
    @inbounds begin
        first = C_indptr[i + 1]
        for p in 0:C_indptr[i + 2] - first-1
            C_indices[first + p + 1] = found[starts[i + 1] + p + 1]
        end
    end
end

function spgemm_hash_csr_fp64!(A_indices::CuVector{Int64}, A_indptr::CuVector{Int64}, B_indices::CuVector{Int64}, B_indptr::CuVector{Int64}, C_indices::CuVector{Int64}, C_indptr::CuVector{Int64}, K::Int64, M::Int64, N::Int64, nnz_A::Int64, nnz_B::Int64, nnz_C_cap::Int64)
    backend = CUDABackend()
    counts = KernelAbstractions.allocate(backend, Int64, M)
    starts = KernelAbstractions.allocate(backend, Int64, M + 1)
    found = KernelAbstractions.allocate(backend, Int64, nnz_C_cap)
    row_bound(backend, 256)(A_indices, A_indptr, B_indptr, counts, N; ndrange=M)
    running_sum(backend, 256)(counts, starts, M; ndrange=1)
    row_columns(backend, 256)(A_indices, A_indptr, B_indices, B_indptr, starts, found, counts; ndrange=M)
    running_sum(backend, 256)(counts, C_indptr, M; ndrange=1)
    copy_row(backend, 256)(found, starts, C_indptr, C_indices; ndrange=M)
    KernelAbstractions.unsafe_free!(counts)
    KernelAbstractions.unsafe_free!(starts)
    KernelAbstractions.unsafe_free!(found)
    return
end
