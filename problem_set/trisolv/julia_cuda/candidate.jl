using CUDA

# Solve one unknown, then remove it from every later row.
function copy_vector(b, r, ni)
    i = Int64((blockIdx().x - 1) * blockDim().x + threadIdx().x - 1)
    (i >= ni) && return
    @inbounds begin
        r[i + 1] = b[i + 1]
    end
    return
end

function solve_row(L, r, x, j, N)
    @inbounds begin
        x[j + 1] = r[j + 1] / L[j * N + j + 1]
    end
    return
end

function eliminate(L, r, x, j, N, nc)
    c = Int64((blockIdx().x - 1) * blockDim().x + threadIdx().x - 1)
    (c >= nc) && return
    @inbounds begin
        i = j + 1 + c
        r[i + 1] = r[i + 1] - L[i * N + j + 1] * x[j + 1]
    end
    return
end

function trisolv_fp64!(L::CuVector{Float64}, b::CuVector{Float64}, x::CuVector{Float64}, N::Int64)
    r = CuArray{Float64}(undef, N)
    @cuda threads=256 blocks=cld(N, 256) copy_vector(b, r, N)
    for j in 0:N-1
        @cuda threads=1 blocks=1 solve_row(L, r, x, j, N)
        if j + 1 < N
            @cuda threads=256 blocks=cld(N - j - 1, 256) eliminate(L, r, x, j, N, N - j - 1)
        end
    end
    CUDA.unsafe_free!(r)
    return
end
