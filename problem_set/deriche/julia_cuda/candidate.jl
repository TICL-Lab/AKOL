using CUDA

# One thread per image line, first along j and then along i. Lines start `across` apart, pixels `along` apart.
function filter_line(src, dst, length, across, along, a1, a2, a3, a4, b1, b2, ni)
    i = Int64((blockIdx().x - 1) * blockDim().x + threadIdx().x - 1)
    (i >= ni) && return
    @inbounds begin
        x1 = 0.0
        y1 = 0.0
        y2 = 0.0
        for p in 0:length-1
            x0 = src[i * across + p * along + 1]
            y0 = a1 * x0 + a2 * x1 + b1 * y1 + b2 * y2
            dst[i * across + p * along + 1] = y0
            x1 = x0
            y2 = y1
            y1 = y0
        end
        r1 = 0.0
        r2 = 0.0
        s1 = 0.0
        s2 = 0.0
        for m in 0:length-1
            q = i * across + (length - 1 - m) * along
            s0 = a3 * r1 + a4 * r2 + b1 * s1 + b2 * s2
            dst[q + 1] = dst[q + 1] + s0
            r2 = r1
            r1 = src[q + 1]
            s2 = s1
            s1 = s0
        end
    end
    return
end

function deriche_fp64!(imgIn::CuVector{Float64}, imgOut::CuVector{Float64}, H::Int64, W::Int64, alpha::Float64)
    e = exp(-alpha)
    k = (1.0 - e) * (1.0 - e) / (1.0 + 2.0 * alpha * e - exp(2.0 * alpha))
    a2 = k * e * (alpha - 1.0)
    a3 = k * e * (alpha + 1.0)
    a4 = (-k) * exp((-2.0) * alpha)
    b1 = 2.0^(-alpha)
    b2 = -exp((-2.0) * alpha)
    t = CuArray{Float64}(undef, W * H)
    @cuda threads=256 blocks=cld(W, 256) filter_line(imgIn, t, H, H, 1, k, a2, a3, a4, b1, b2, W)
    @cuda threads=256 blocks=cld(H, 256) filter_line(t, imgOut, W, 1, H, k, a2, a3, a4, b1, b2, H)
    CUDA.unsafe_free!(t)
    return
end
