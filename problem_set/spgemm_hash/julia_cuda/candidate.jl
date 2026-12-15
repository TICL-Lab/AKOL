using CUDA

# One thread per row keeps a sorted list of the columns found so far.
function row_bound(A_indices, A_indptr, B_indptr, bound, N, ni)
    i = Int64((blockIdx().x - 1) * blockDim().x + threadIdx().x - 1)
    (i >= ni) && return
    @inbounds begin
        n = 0
        for p in A_indptr[i + 1]:A_indptr[i + 2]-1
            j = A_indices[p + 1]
            n = n + B_indptr[j + 2] - B_indptr[j + 1]
        end
        bound[i + 1] = ifelse(n < N, n, N)
    end
    return
end

function running_sum(counts, starts, M)
    @inbounds begin
        total = 0
        starts[1] = 0
        for i in 0:M-1
            total = total + counts[i + 1]
            starts[i + 2] = total
        end
    end
    return
end

function row_columns(A_indices, A_indptr, B_indices, B_indptr, starts, found, counts, ni)
    i = Int64((blockIdx().x - 1) * blockDim().x + threadIdx().x - 1)
    (i >= ni) && return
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
    return
end

function copy_row(found, starts, C_indptr, C_indices, ni)
    i = Int64((blockIdx().x - 1) * blockDim().x + threadIdx().x - 1)
    (i >= ni) && return
    @inbounds begin
        first = C_indptr[i + 1]
        for p in 0:C_indptr[i + 2] - first-1
            C_indices[first + p + 1] = found[starts[i + 1] + p + 1]
        end
    end
    return
end

function spgemm_hash_csr_fp64!(A_indices::CuVector{Int64}, A_indptr::CuVector{Int64}, B_indices::CuVector{Int64}, B_indptr::CuVector{Int64}, C_indices::CuVector{Int64}, C_indptr::CuVector{Int64}, K::Int64, M::Int64, N::Int64, nnz_A::Int64, nnz_B::Int64, nnz_C_cap::Int64)
    counts = CuArray{Int64}(undef, M)
    starts = CuArray{Int64}(undef, M + 1)
    found = CuArray{Int64}(undef, nnz_C_cap)
    @cuda threads=256 blocks=cld(M, 256) row_bound(A_indices, A_indptr, B_indptr, counts, N, M)
    @cuda threads=1 blocks=1 running_sum(counts, starts, M)
    @cuda threads=256 blocks=cld(M, 256) row_columns(A_indices, A_indptr, B_indices, B_indptr, starts, found, counts, M)
    @cuda threads=1 blocks=1 running_sum(counts, C_indptr, M)
    @cuda threads=256 blocks=cld(M, 256) copy_row(found, starts, C_indptr, C_indices, M)
    CUDA.unsafe_free!(counts)
    CUDA.unsafe_free!(starts)
    CUDA.unsafe_free!(found)
    return
end
