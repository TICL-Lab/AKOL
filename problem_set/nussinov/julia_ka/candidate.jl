using CUDA, KernelAbstractions

# One launch per diagonal, j = i + d.
@kernel function diagonal(@Const(seq), table, d, N, complement_sum, bonus)
    i = @index(Global, Linear) - 1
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
end

function nussinov_fp64!(seq::CuVector{Int32}, table::CuVector{Int32}, N::Int64, complement_sum::Int64, pair_bonus::Int64)
    backend = CUDABackend()
    if 1 < N
        diagonal(backend, 256)(seq, table, 1, N, complement_sum, 0; ndrange=N - 1)
    end
    for d in 2:N-1
        diagonal(backend, 256)(seq, table, d, N, complement_sum, pair_bonus; ndrange=N - d)
    end
    return
end
