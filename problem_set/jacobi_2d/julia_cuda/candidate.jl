using CUDA

# One thread per interior cell, one launch per sweep.
function sweep(A, B, N, ni, nj)
    j = Int64((blockIdx().x - 1) * blockDim().x + threadIdx().x - 1)
    i = Int64((blockIdx().y - 1) * blockDim().y + threadIdx().y - 1)
    (i >= ni || j >= nj) && return
    @inbounds begin
        p = (i + 1) * N + j + 1
        B[p + 1] = 0.2 * (A[p + 1] + A[p] + A[p + 2] + A[p + N + 1] + A[p - N + 1])
    end
    return
end

function jacobi_2d_fp64!(A::CuVector{Float64}, B::CuVector{Float64}, N::Int64, TSTEPS::Int64)
    for t in 0:TSTEPS-1
        @cuda threads=(16, 16) blocks=(cld(N - 2, 16), cld(N - 2, 16)) sweep(A, B, N, N - 2, N - 2)
        @cuda threads=(16, 16) blocks=(cld(N - 2, 16), cld(N - 2, 16)) sweep(B, A, N, N - 2, N - 2)
    end
    return
end
