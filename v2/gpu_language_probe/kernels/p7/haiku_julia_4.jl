using CUDA

const _SPTRSV_BUF = Ref{Any}(nothing)   # scratch kept between calls (allowed)

# One warp per (step, row) item. Items are claimed in order from a global counter
# (step-major), so every dependency of a claimed item is claimed earlier and is
# therefore being processed by a running warp: no deadlock with spinning.
function sptrsv_all_kernel!(row_ptr, col_idx, val, b, z, x, xall, xs, flags, counter,
                            n::Int, m::Int, R::Int)
    @inbounds begin
        lane = (threadIdx().x - 1) & 31
        total = n * R
        while true
            t0 = Int32(0)
            if lane == 0
                t0 = CUDA.atomic_add!(pointer(counter, 1), Int32(1))
            end
            t = Int(CUDA.shfl_sync(0xffffffff, t0, 0))
            if t >= total
                break
            end
            k = t ÷ n
            i0 = t - k * n          # 0-based row
            i1 = i0 + 1             # 1-based row
            base = k * n            # offset of step k in flags / xall (1-based: base + i1)
            start = Int(row_ptr[i1]) + 1
            diag = Int(row_ptr[i1 + 1])
            s = 0.0
            p = start + lane
            while p < diag
                c = Int(col_idx[p]) + 1
                # wait until x_k[c] is final
                while CUDA.atomic_add!(pointer(flags, base + c), Int32(0)) == Int32(0)
                end
                CUDA.threadfence()
                xv = CUDA.atomic_add!(pointer(xall, base + c), 0.0)   # coherent read
                s += val[p] * xv
                p += 32
            end
            off = 16
            while off > 0
                s += CUDA.shfl_down_sync(0xffffffff, s, off)
                off ÷= 2
            end
            if lane == 0
                rhs = b[i1]
                isch = (i0 % 4) == 0
                j = i0 ÷ 4
                if isch
                    rhs += 0.5 * z[k * m + j + 1]
                    if k > 0
                        r2 = m - 1 - j                      # mirrored chain index
                        # wait for x_{k-1}[4*r2] final
                        while CUDA.atomic_add!(pointer(flags, (k - 1) * n + 4 * r2 + 1), Int32(0)) == Int32(0)
                        end
                        CUDA.threadfence()
                        pv = CUDA.atomic_add!(pointer(xs, (k - 1) * m + r2 + 1), 0.0)
                        rhs += 0.5 * Float64((pv > 0.0) - (pv < 0.0))
                    end
                end
                xi = (rhs - s) / val[diag]
                xall[base + i1] = xi
                if k == R - 1
                    x[i1] = xi
                end
                if isch
                    xs[k * m + j + 1] = xi
                end
                CUDA.threadfence()
                CUDA.atomic_xchg!(pointer(flags, base + i1), Int32(1))
            end
        end
    end
    return nothing
end

function sptrsv!(row_ptr, col_idx, val, b, z, n, R, x, xs)
    m = (n + 3) ÷ 4
    total = n * R
    st = _SPTRSV_BUF[]
    if st === nothing || length(st.flags) < total || length(st.xall) < total
        st = (flags = CUDA.zeros(Int32, total),
              xall = CUDA.zeros(Float64, total),
              counter = CUDA.zeros(Int32, 1))
        _SPTRSV_BUF[] = st
    end
    fill!(view(st.flags, 1:total), Int32(0))
    fill!(st.counter, Int32(0))
    blocks = min(cld(total, 4), 1024)
    @cuda threads=128 blocks=blocks sptrsv_all_kernel!(row_ptr, col_idx, val, b, z, x,
                                                       st.xall, xs, st.flags, st.counter,
                                                       Int(n), Int(m), Int(R))
    return nothing
end
