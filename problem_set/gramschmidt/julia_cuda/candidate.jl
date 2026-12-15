using CUDA

# Four launches per column.
function column_norm(A, R, k, M, N)
    @inbounds begin
        s = 0.0
        for i in 0:M-1
            a = A[i * N + k + 1]
            s = s + a * a
        end
        R[k * N + k + 1] = sqrt(s)
    end
    return
end

function scale_column(A, Q, R, k, N, ni)
    i = Int64((blockIdx().x - 1) * blockDim().x + threadIdx().x - 1)
    (i >= ni) && return
    @inbounds begin
        Q[i * N + k + 1] = A[i * N + k + 1] / R[k * N + k + 1]
    end
    return
end

function project(A, Q, R, k, M, N, nc)
    c = Int64((blockIdx().x - 1) * blockDim().x + threadIdx().x - 1)
    (c >= nc) && return
    @inbounds begin
        j = k + 1 + c
        s = 0.0
        for i in 0:M-1
            s = s + Q[i * N + k + 1] * A[i * N + j + 1]
        end
        R[k * N + j + 1] = s
    end
    return
end

function subtract(A, Q, R, k, N, ni, nc)
    c = Int64((blockIdx().x - 1) * blockDim().x + threadIdx().x - 1)
    i = Int64((blockIdx().y - 1) * blockDim().y + threadIdx().y - 1)
    (i >= ni || c >= nc) && return
    @inbounds begin
        j = k + 1 + c
        A[i * N + j + 1] = A[i * N + j + 1] - Q[i * N + k + 1] * R[k * N + j + 1]
    end
    return
end

function gramschmidt_fp64!(A::CuVector{Float64}, Q::CuVector{Float64}, R::CuVector{Float64}, M::Int64, N::Int64)
    for k in 0:N-1
        @cuda threads=1 blocks=1 column_norm(A, R, k, M, N)
        @cuda threads=256 blocks=cld(M, 256) scale_column(A, Q, R, k, N, M)
        if k + 1 < N
            @cuda threads=256 blocks=cld(N - k - 1, 256) project(A, Q, R, k, M, N, N - k - 1)
            @cuda threads=(16, 16) blocks=(cld(N - k - 1, 16), cld(M, 16)) subtract(A, Q, R, k, N, M, N - k - 1)
        end
    end
    return
end
