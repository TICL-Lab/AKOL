using CUDA, KernelAbstractions

# Four launches per column.
@kernel function column_norm(@Const(A), R, k, M, N)
    @inbounds begin
        s = 0.0
        for i in 0:M-1
            a = A[i * N + k + 1]
            s = s + a * a
        end
        R[k * N + k + 1] = sqrt(s)
    end
end

@kernel function scale_column(@Const(A), Q, @Const(R), k, N)
    i = @index(Global, Linear) - 1
    @inbounds begin
        Q[i * N + k + 1] = A[i * N + k + 1] / R[k * N + k + 1]
    end
end

@kernel function project(@Const(A), @Const(Q), R, k, M, N)
    c = @index(Global, Linear) - 1
    @inbounds begin
        j = k + 1 + c
        s = 0.0
        for i in 0:M-1
            s = s + Q[i * N + k + 1] * A[i * N + j + 1]
        end
        R[k * N + j + 1] = s
    end
end

@kernel function subtract(A, @Const(Q), @Const(R), k, N)
    c1, i1 = @index(Global, NTuple)
    i, c = i1 - 1, c1 - 1
    @inbounds begin
        j = k + 1 + c
        A[i * N + j + 1] = A[i * N + j + 1] - Q[i * N + k + 1] * R[k * N + j + 1]
    end
end

function gramschmidt_fp64!(A::CuVector{Float64}, Q::CuVector{Float64}, R::CuVector{Float64}, M::Int64, N::Int64)
    backend = CUDABackend()
    for k in 0:N-1
        column_norm(backend, 256)(A, R, k, M, N; ndrange=1)
        scale_column(backend, 256)(A, Q, R, k, N; ndrange=M)
        if k + 1 < N
            project(backend, 256)(A, Q, R, k, M, N; ndrange=N - k - 1)
            subtract(backend, (16, 16))(A, Q, R, k, N; ndrange=(N - k - 1, M))
        end
    end
    return
end
