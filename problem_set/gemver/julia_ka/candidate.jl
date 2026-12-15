using CUDA, KernelAbstractions

# One launch per line of the definition.
@kernel function rank_two_update(A, @Const(u1), @Const(u2), @Const(v1), @Const(v2), N)
    j1, i1 = @index(Global, NTuple)
    i, j = i1 - 1, j1 - 1
    @inbounds begin
        A[i * N + j + 1] = A[i * N + j + 1] + u1[i + 1] * v1[j + 1] + u2[i + 1] * v2[j + 1]
    end
end

@kernel function transposed_product(@Const(A), x, @Const(y), @Const(z), N, beta)
    i = @index(Global, Linear) - 1
    @inbounds begin
        s = 0.0
        for j in 0:N-1
            s = s + A[j * N + i + 1] * y[j + 1]
        end
        x[i + 1] = x[i + 1] + beta * s + z[i + 1]
    end
end

@kernel function product(@Const(A), w, @Const(x), N, alpha)
    i = @index(Global, Linear) - 1
    @inbounds begin
        s = 0.0
        for j in 0:N-1
            s = s + A[i * N + j + 1] * x[j + 1]
        end
        w[i + 1] = w[i + 1] + alpha * s
    end
end

function gemver_fp64!(A::CuVector{Float64}, u1::CuVector{Float64}, u2::CuVector{Float64}, v1::CuVector{Float64}, v2::CuVector{Float64}, w::CuVector{Float64}, x::CuVector{Float64}, y::CuVector{Float64}, z::CuVector{Float64}, N::Int64, alpha::Float64, beta::Float64)
    backend = CUDABackend()
    rank_two_update(backend, (16, 16))(A, u1, u2, v1, v2, N; ndrange=(N, N))
    transposed_product(backend, 256)(A, x, y, z, N, beta; ndrange=N)
    product(backend, 256)(A, w, x, N, alpha; ndrange=N)
    return
end
