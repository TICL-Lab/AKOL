using CUDA, KernelAbstractions

# One thread per interior cell, one launch per sweep.
@kernel function sweep(@Const(A), B, N)
    j1, i1 = @index(Global, NTuple)
    i, j = i1 - 1, j1 - 1
    @inbounds begin
        p = (i + 1) * N + j + 1
        B[p + 1] = 0.2 * (A[p + 1] + A[p] + A[p + 2] + A[p + N + 1] + A[p - N + 1])
    end
end

function jacobi_2d_fp64!(A::CuVector{Float64}, B::CuVector{Float64}, N::Int64, TSTEPS::Int64)
    backend = CUDABackend()
    for t in 0:TSTEPS-1
        sweep(backend, (16, 16))(A, B, N; ndrange=(N - 2, N - 2))
        sweep(backend, (16, 16))(B, A, N; ndrange=(N - 2, N - 2))
    end
    return
end
