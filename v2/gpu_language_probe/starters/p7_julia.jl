# Starter (P7, CUDA.jl): R forward substitutions, one kernel launch per step.
# One warp per row, rows in index order ("sync-free"): each lane takes every
# 32nd off-diagonal entry of the row, waits until the row it reads is final
# for this step (a per-row flag), and accumulates; the warp sums the lanes,
# lane 0 writes x[i] and then sets the row's flag. The flags are zeroed once
# per call; step k marks a final row with the value k + 1.
# Correct and simple; this is the file to make fast.
using CUDA

const _FLAGS = Ref{Any}(nothing)   # scratch kept between calls (allowed)

function sptrsv_step_kernel!(row_ptr, col_idx, val, b, z, x, xs, flags, n::Int, m::Int, k::Int32)
    t = (blockIdx().x - 1) * blockDim().x + threadIdx().x - 1     # 0-based thread id
    row = t ÷ 32                                                    # 0-based row of this warp
    lane = t % 32
    @inbounds if row < n                                            # whole warps leave together
        i = row + 1                                                 # 1-based row
        tag = k + Int32(1)
        start = row_ptr[i] + 1                                      # 1-based first entry
        diag = row_ptr[i + 1]                                       # 1-based diagonal (stored last)
        s = 0.0
        p = start + lane
        while p < diag
            c = col_idx[p] + 1                                      # col_idx is 0-based
            while CUDA.atomic_add!(pointer(flags, c), Int32(0)) != tag   # wait until x[c] is final
            end
            CUDA.threadfence()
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
                j = row ÷ 4                                         # 0-based chain row
                rhs += 0.5 * z[k * m + j + 1]
                if k > 0
                    pv = xs[(k - 1) * m + (m - 1 - j) + 1]          # mirrored chain row of step k-1
                    rhs += 0.5 * Float64((pv > 0.0) - (pv < 0.0))
                end
            end
            xi = (rhs - s) / val[diag]
            x[i] = xi
            if row % 4 == 0
                xs[k * m + row ÷ 4 + 1] = xi
            end
            CUDA.threadfence()
            CUDA.atomic_xchg!(pointer(flags, i), tag)               # publish: x[i] is final
        end
    end
    return nothing
end

function sptrsv!(row_ptr, col_idx, val, b, z, n, R, x, xs)
    flags = _FLAGS[]
    if flags === nothing || length(flags) < n
        flags = CUDA.zeros(Int32, max(n, 1))
        _FLAGS[] = flags
    end
    fill!(flags, Int32(0))
    m = (n + 3) ÷ 4
    threads = 128                                                   # 4 rows per block
    blocks = cld(n * 32, threads)
    for k in 0:R-1
        @cuda threads=threads blocks=blocks sptrsv_step_kernel!(row_ptr, col_idx, val, b, z, x, xs, flags,
                                                                Int(n), Int(m), Int32(k))
    end
    return nothing
end
