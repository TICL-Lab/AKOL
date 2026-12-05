using CUDA

# Sync-free warp-per-row forward substitution.
# x is reset to NaN before every step; a final value is never NaN, so a
# single 64-bit atomic read of x[c] doubles as the "ready" flag.
# No separate flags, no fences: the only shared data is x[c] itself.

function sptrsv_step_kernel2!(row_ptr, col_idx, val, b, z, x, xs, n::Int, m::Int, k::Int)
    t = (blockIdx().x - 1) * blockDim().x + threadIdx().x - 1     # 0-based thread id
    row = t ÷ 32                                                    # 0-based row
    lane = t % 32
    @inbounds if row < n
        i = row + 1
        start = row_ptr[i] + 1                                      # 1-based first entry
        diag = row_ptr[i + 1]                                       # 1-based diagonal
        s = 0.0
        p = start + lane
        while p < diag
            c = col_idx[p] + 1
            ptr = pointer(x, c)
            v = CUDA.atomic_add!(ptr, 0.0)                          # relaxed atomic read
            while isnan(v)
                v = CUDA.atomic_add!(ptr, 0.0)
            end
            s += val[p] * v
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
                    pv = xs[(k - 1) * m + (m - 1 - j) + 1]
                    rhs += 0.5 * Float64((pv > 0.0) - (pv < 0.0))
                end
            end
            xi = (rhs - s) / val[diag]
            x[i] = xi
            if row % 4 == 0
                xs[k * m + row ÷ 4 + 1] = xi
            end
        end
    end
    return nothing
end

function sptrsv!(row_ptr, col_idx, val, b, z, n, R, x, xs)
    m = (n + 3) ÷ 4
    threads = 256
    blocks = cld(n * 32, threads)
    for k in 0:R-1
        fill!(x, NaN)
        @cuda threads=threads blocks=blocks sptrsv_step_kernel2!(row_ptr, col_idx, val, b, z, x, xs,
                                                                 Int(n), Int(m), Int(k))
    end
    return nothing
end
