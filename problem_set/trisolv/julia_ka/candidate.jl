using CUDA, KernelAbstractions

# Solve one unknown, then remove it from every later row.
@kernel function copy_vector(@Const(b), r)
    i = @index(Global, Linear) - 1
    @inbounds begin
        r[i + 1] = b[i + 1]
    end
end

@kernel function solve_row(@Const(L), @Const(r), x, j, N)
    @inbounds begin
        x[j + 1] = r[j + 1] / L[j * N + j + 1]
    end
end

@kernel function eliminate(@Const(L), r, @Const(x), j, N)
    c = @index(Global, Linear) - 1
    @inbounds begin
        i = j + 1 + c
        r[i + 1] = r[i + 1] - L[i * N + j + 1] * x[j + 1]
    end
end

function trisolv_fp64!(L::CuVector{Float64}, b::CuVector{Float64}, x::CuVector{Float64}, N::Int64)
    backend = CUDABackend()
    r = KernelAbstractions.allocate(backend, Float64, N)
    copy_vector(backend, 256)(b, r; ndrange=N)
    for j in 0:N-1
        solve_row(backend, 256)(L, r, x, j, N; ndrange=1)
        if j + 1 < N
            eliminate(backend, 256)(L, r, x, j, N; ndrange=N - j - 1)
        end
    end
    KernelAbstractions.unsafe_free!(r)
    return
end
