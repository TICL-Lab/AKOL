using CUDA

# Scratch kept between calls (allowed): solution buffer for all steps, flags, stamp.
const _SCR = Ref{Any}(nothing)
const _STAMP = Ref{Int32}(Int32(0))

# One persistent kernel for all R steps. Work item w = k*n + row (step-major),
# processed by grid-stride over warps. Every dependency of an item has a smaller w,
# and all warps are resident (grid is far below device capacity), so spinning is safe.
function sptrsv_all_kernel!(row_ptr, col_idx, val, b, z, X, x, xs, flags,
                            n::Int, m::Int, R::Int, stamp::Int32)
    tid = Int(threadIdx().x) - 1
    lane = tid & 31
    wib = tid >> 5
    g = (Int(blockIdx().x) - 1) * 4 + wib
    stride = Int(gridDim().x) * 4
    total = R * n
    @inbounds begin
        w = g
        while w < total
            k = w ÷ n
            row = w - k * n                 # 0-based row
            i = row + 1                     # 1-based row
            base = k * n                    # offset of step k in X / flags (0-based)
            isch = (row % 4 == 0)
            j = row ÷ 4
            mir = (k - 1) * n + 4 * (m - 1 - j)   # 0-based index of mirrored row in step k-1

            # lane 0 waits for the mirrored chain row of the previous step
            if lane == 0 && k > 0 && isch
                while CUDA.atomic_add!(pointer(flags, mir + 1), Int32(0)) != stamp
                end
                CUDA.threadfence()
            end

            start = Int(row_ptr[i]) + 1
            diag = Int(row_ptr[i + 1])      # 1-based diagonal position
            s = 0.0
            p = start + lane
            while p < diag
                c = Int(col_idx[p]) + 1
                while CUDA.atomic_add!(pointer(flags, base + c), Int32(0)) != stamp
                end
                CUDA.threadfence()
                s += val[p] * X[base + c]
                p += 32
            end

            off = 16
            while off > 0
                s += CUDA.shfl_down_sync(0xffffffff, s, off)
                off ÷= 2
            end

            if lane == 0
                rhs = b[i]
                if isch
                    rhs += 0.5 * z[k * m + j + 1]
                    if k > 0
                        pv = X[mir + 1]
                        rhs += 0.5 * Float64((pv > 0.0) - (pv < 0.0))
                    end
                end
                xi = (rhs - s) / val[diag]
                X[base + i] = xi
                if k == R - 1
                    x[i] = xi
                end
                if isch
                    xs[k * m + j + 1] = xi
                end
                CUDA.threadfence()
                CUDA.atomic_xchg!(pointer(flags, base + i), stamp)
            end

            w += stride
        end
    end
    return nothing
end

function sptrsv!(row_ptr, col_idx, val, b, z, n, R, x, xs)
    n = Int(n)
    R = Int(R)
    m = (n + 3) ÷ 4
    need = R * n

    scr = _SCR[]
    if scr === nothing || length(scr.flags) < need || length(scr.X) < need
        scr = (flags = CUDA.zeros(Int32, max(need, 1)), X = CUDA.zeros(Float64, max(need, 1)))
        _SCR[] = scr
    end
    flags = scr.flags
    X = scr.X

    st = _STAMP[]
    if st == typemax(Int32) - Int32(1)
        fill!(flags, Int32(0))
        st = Int32(0)
    end
    stamp = st + Int32(1)
    _STAMP[] = stamp

    threads = 128
    blocks = max(1, min(160, cld(need, 4)))
    @cuda threads=threads blocks=blocks sptrsv_all_kernel!(row_ptr, col_idx, val, b, z, X, x, xs, flags,
                                                          n, Int(m), R, stamp)
    return nothing
end
