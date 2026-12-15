using CUDA, KernelAbstractions

# One work item per element of C. Arrays are flat and row-major.
@kernel function gemm_kernel!(C, @Const(A), @Const(B), NJ, NK, alpha, beta)
    jj, ii = @index(Global, NTuple)
    i, j = ii - 1, jj - 1
    s = 0.0
    for k in 0:NK-1
        @inbounds s += A[i*NK+k+1] * B[k*NJ+j+1]
    end
    @inbounds C[i*NJ+j+1] = beta * C[i*NJ+j+1] + alpha * s
end

function gemm_fp64!(A::CuVector{Float64}, B::CuVector{Float64}, C::CuVector{Float64}, NI::Int64, NJ::Int64, NK::Int64, alpha::Float64, beta::Float64)
    gemm_kernel!(CUDABackend(), (16, 16))(C, A, B, NJ, NK, alpha, beta; ndrange=(NJ, NI))
    return
end
