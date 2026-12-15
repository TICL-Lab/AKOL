using CUDA

# One thread per element of C. Arrays are flat and row-major.
function gemm_kernel(A, B, C, NI, NJ, NK, alpha, beta)
    i = (blockIdx().y - 1) * blockDim().y + threadIdx().y - 1
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x - 1
    (i >= NI || j >= NJ) && return
    s = 0.0
    for k in 0:NK-1
        @inbounds s += A[i*NK+k+1] * B[k*NJ+j+1]
    end
    @inbounds C[i*NJ+j+1] = beta * C[i*NJ+j+1] + alpha * s
    return
end

function gemm_fp64!(A::CuVector{Float64}, B::CuVector{Float64}, C::CuVector{Float64}, NI::Int64, NJ::Int64, NK::Int64, alpha::Float64, beta::Float64)
    @cuda threads=(16, 16) blocks=(cld(NJ, 16), cld(NI, 16)) gemm_kernel(A, B, C, NI, NJ, NK, alpha, beta)
    return
end
