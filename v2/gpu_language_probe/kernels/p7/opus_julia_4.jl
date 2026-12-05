using CUDA

const _FLAGS = Ref{Any}(nothing)
const _CLONG = Ref{Any}(nothing)
const _CNT = Ref{Any}(nothing)

function classify_kernel!(row_ptr, clong, n::Int, nch::Int)
    t = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    @inbounds if t <= nch
        lo = (t - 1) * 32
        hi = min(lo + 32, n)
        mx = Int64(0)
        r = lo
        while r < hi
            len = row_ptr[r + 2] - row_ptr[r + 1]
            mx = max(mx, len)
            r += 1
        end
        clong[t] = mx > 48 ? UInt8(1) : UInt8(0)
    end
    return nothing
end

@inline function chain_rhs(b, z, xs, row::Int, i::Int, m::Int, k::Int32)
    rhs = @inbounds b[i]
    if row % 4 == 0
        j = row ÷ 4
        rhs = rhs + 0.5 * (@inbounds z[k * m + j + 1])
        if k > 0
            pv = @inbounds xs[(k - 1) * m + (m - 1 - j) + 1]
            rhs = rhs + 0.5 * Float64((pv > 0.0) - (pv < 0.0))
        end
    end
    return rhs
end

function step_kernel!(row_ptr, col_idx, val, b, z, x, xs, flags, clong, counter,
                      n::Int, m::Int, nch::Int, k::Int32)
    lane = (threadIdx().x - 1) % 32
    tag = k + Int32(1)
    tk = Int32(0)
    if lane == 0
        tk = CUDA.atomic_add!(pointer(counter, Int(k) + 1), Int32(1))
    end
    off = 16
    while off > 0
        tk += CUDA.shfl_xor_sync(0xffffffff, tk, off)
        off ÷= 2
    end
    chunk = Int(tk)
    if chunk >= nch
        return nothing
    end
    @inbounds if clong[chunk + 1] == UInt8(0)
        # one thread per row, non-blocking polling
        row = chunk * 32 + lane
        active = row < n
        done = !active
        i = row + 1
        start = Int64(0)
        diag = Int64(0)
        q = Int64(0)
        if active
            start = row_ptr[i] + 1
            diag = row_ptr[i + 1]
            q = start
        end
        while true
            if !done
                while q < diag
                    c = col_idx[q] + 1
                    f = CUDA.atomic_add!(pointer(flags, c), Int32(0))
                    if f != tag
                        break
                    end
                    q += 1
                end
                if q == diag
                    CUDA.threadfence()
                    s = 0.0
                    p = start
                    while p < diag
                        s += val[p] * x[col_idx[p] + 1]
                        p += 1
                    end
                    rhs = chain_rhs(b, z, xs, row, i, m, k)
                    xi = (rhs - s) / val[diag]
                    x[i] = xi
                    if row % 4 == 0
                        xs[k * m + row ÷ 4 + 1] = xi
                    end
                    CUDA.threadfence()
                    CUDA.atomic_xchg!(pointer(flags, i), tag)
                    done = true
                end
            end
            if CUDA.vote_all_sync(0xffffffff, done)
                break
            end
        end
    else
        # warp per row, rows of the chunk in order
        r = 0
        while r < 32
            row = chunk * 32 + r
            if row >= n
                break
            end
            i = row + 1
            start = row_ptr[i] + 1
            diag = row_ptr[i + 1]
            p = start + lane
            while p < diag
                c = col_idx[p] + 1
                while CUDA.atomic_add!(pointer(flags, c), Int32(0)) != tag
                end
                p += 32
            end
            CUDA.threadfence()
            s = 0.0
            p = start + lane
            while p < diag
                s += val[p] * x[col_idx[p] + 1]
                p += 32
            end
            o = 16
            while o > 0
                s += CUDA.shfl_xor_sync(0xffffffff, s, o)
                o ÷= 2
            end
            if lane == 0
                rhs = chain_rhs(b, z, xs, row, i, m, k)
                xi = (rhs - s) / val[diag]
                x[i] = xi
                if row % 4 == 0
                    xs[k * m + row ÷ 4 + 1] = xi
                end
                CUDA.threadfence()
                CUDA.atomic_xchg!(pointer(flags, i), tag)
            end
            CUDA.sync_warp()
            r += 1
        end
    end
    return nothing
end

function sptrsv!(row_ptr, col_idx, val, b, z, n, R, x, xs)
    n = Int(n); R = Int(R)
    m = (n + 3) ÷ 4
    nch = cld(n, 32)
    flags = _FLAGS[]
    if flags === nothing || length(flags) < n
        flags = CUDA.zeros(Int32, max(n, 1))
        _FLAGS[] = flags
    end
    clong = _CLONG[]
    if clong === nothing || length(clong) < nch
        clong = CUDA.zeros(UInt8, max(nch, 1))
        _CLONG[] = clong
    end
    cnt = _CNT[]
    if cnt === nothing || length(cnt) < R
        cnt = CUDA.zeros(Int32, max(R, 64))
        _CNT[] = cnt
    end
    fill!(flags, Int32(0))
    fill!(cnt, Int32(0))
    @cuda threads=256 blocks=cld(nch, 256) classify_kernel!(row_ptr, clong, n, nch)
    threads = 128
    blocks = cld(nch, 4)
    for k in 0:R-1
        @cuda threads=threads blocks=blocks step_kernel!(row_ptr, col_idx, val, b, z, x, xs,
                                                         flags, clong, cnt, n, m, nch, Int32(k))
    end
    return nothing
end
