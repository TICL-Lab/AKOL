using CUDA

# One launch per line of the definition.
function rank_two_update(A, u1, u2, v1, v2, N, ni, nj)
    j = Int64((blockIdx().x - 1) * blockDim().x + threadIdx().x - 1)
    i = Int64((blockIdx().y - 1) * blockDim().y + threadIdx().y - 1)
    (i >= ni || j >= nj) && return
    @inbounds begin
        A[i * N + j + 1] = A[i * N + j + 1] + u1[i + 1] * v1[j + 1] + u2[i + 1] * v2[j + 1]
    end
    return
end

function transposed_product(A, x, y, z, N, beta, ni)
    i = Int64((blockIdx().x - 1) * blockDim().x + threadIdx().x - 1)
    (i >= ni) && return
    @inbounds begin
        s = 0.0
        for j in 0:N-1
            s = s + A[j * N + i + 1] * y[j + 1]
        end
        x[i + 1] = x[i + 1] + beta * s + z[i + 1]
    end
    return
end

function product(A, w, x, N, alpha, ni)
    i = Int64((blockIdx().x - 1) * blockDim().x + threadIdx().x - 1)
    (i >= ni) && return
    @inbounds begin
        s = 0.0
        for j in 0:N-1
            s = s + A[i * N + j + 1] * x[j + 1]
        end
        w[i + 1] = w[i + 1] + alpha * s
    end
    return
end

function gemver_fp64!(A::CuVector{Float64}, u1::CuVector{Float64}, u2::CuVector{Float64}, v1::CuVector{Float64}, v2::CuVector{Float64}, w::CuVector{Float64}, x::CuVector{Float64}, y::CuVector{Float64}, z::CuVector{Float64}, N::Int64, alpha::Float64, beta::Float64)
    @cuda threads=(16, 16) blocks=(cld(N, 16), cld(N, 16)) rank_two_update(A, u1, u2, v1, v2, N, N, N)
    @cuda threads=256 blocks=cld(N, 256) transposed_product(A, x, y, z, N, beta, N)
    @cuda threads=256 blocks=cld(N, 256) product(A, w, x, N, alpha, N)
    return
end
