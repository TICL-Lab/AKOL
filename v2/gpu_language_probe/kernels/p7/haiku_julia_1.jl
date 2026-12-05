# Sync-free SpTRSV, one warp per row, one launch per step.
# Change from the starter: each lane first waits on the flags of all its
# entries, then a single threadfence per row, then it reads x and accumulates.
using CUDA

const _FLAGS2 = Ref{Any}(nothing)   # scratch kept between calls (allowed)

function sptrsv_step_kernel2!(row_ptr, col_idx, val, b, z, x, xs, flags, n::Int, m::Int, k::Int32)
    t = (blockIdx().x - 1) * blockDim().x + threadIdx().x - 1
    row = t ÷ 32
    lane = t % 32
    @inbounds if row < n
        i = row + 1
        tag = k + Int32(1)
        start = row_ptr[i] + 1
        diag = row_ptr[i + 1]
        # phase 1: wait for every dependency of this lane
        p = start + lane
        while p < diag
            c = col_idx[p] + 1
            while CUDA.atomic_add!(pointer(flags, c), Int32(0)) != tag
            end
            p += 32
        end
        CUDA.threadfence()
        # phase 2: accumulate
        s = 0.0
        p = start + lane
        while p < diag
            c = col_idx[p] + 1
            s += val[p] * x[c]
            p += 32
        end
        off = 16
        while off > 0
            s += CUDA.shfl_down_sync(0xffffffff, s, off)
            off ÷= 2
        end
        if lane == 0
            rhs = b[i]
            if row % 4 == 0
                j = row ÷ 4
                rhs += 0.5 * z[k * m + j + 1]
                if k > 0
                    pv = xs[(k - 1) * m + (m - 1 - j) + 1]
                    rhs += 0.5 * Float64((pv > 0.0) - (pv < 0.0))
                end
            end
            xi = (rhs - s) / val[diag]
            x[i] = xi
            if row % 4 == 0
                xs[k * m + row ÷ 4 + 1] = xi
            end
            CUDA.threadfence()
            CUDA.atomic_xchg!(pointer(flags, i), tag)
        end
    end
    return nothing
end

function sptrsv!(row_ptr, col_idx, val, b, z, n, R, x, xs)
    flags = _FLAGS2[]
    if flags === nothing || length(flags) < n
        flags = CUDA.zeros(Int32, max(n, 1))
        _FLAGS2[] = flags
    end
    fill!(flags, Int32(0))
    m = (n + 3) ÷ 4
    threads = 256
    blocks = cld(n * 32, threads)
    for k in 0:R-1
        @cuda threads=threads blocks=blocks sptrsv_step_kernel2!(row_ptr, col_idx, val, b, z, x, xs, flags,
                                                                 Int(n), Int(m), Int32(k))
    end
    return nothing
end
