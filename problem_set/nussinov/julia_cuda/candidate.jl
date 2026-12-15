using CUDA

# One launch per diagonal, j = i + d.
function diagonal(seq, table, d, N, complement_sum, bonus, ni)
    i = Int64((blockIdx().x - 1) * blockDim().x + threadIdx().x - 1)
    (i >= ni) && return
    @inbounds begin
        j = i + d
        pair = Int64(seq[i + 1]) + Int64(seq[j + 1])
        gain = ifelse(pair == complement_sum, bonus, 0) % Int32
        best = max(table[i * N + j + 1], table[i * N + j])
        best = max(best, table[(i + 1) * N + j + 1])
        best = max(best, table[(i + 1) * N + j] + gain)
        for m in 1:d-1
            best = max(best, table[i * N + i + m + 1] + table[(i + m + 1) * N + j + 1])
        end
        table[i * N + j + 1] = best
    end
    return
end

function nussinov_fp64!(seq::CuVector{Int32}, table::CuVector{Int32}, N::Int64, complement_sum::Int64, pair_bonus::Int64)
    if 1 < N
        @cuda threads=256 blocks=cld(N - 1, 256) diagonal(seq, table, 1, N, complement_sum, 0, N - 1)
    end
    for d in 2:N-1
        @cuda threads=256 blocks=cld(N - d, 256) diagonal(seq, table, d, N, complement_sum, pair_bonus, N - d)
    end
    return
end
