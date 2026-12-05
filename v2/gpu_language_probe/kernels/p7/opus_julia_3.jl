using CUDA

const _GFLAG = Ref{Any}(nothing)
const _CNT = Ref{Any}(nothing)

function step_kernel!(row_ptr, col_idx, val, b, z, x, xs, gflag, counters,
                      n::Int, m::Int, k::Int32)
    tid = Int(threadIdx().x) - 1
    w = tid ÷ 32
    lane = tid % 32
    xsh = CuStaticSharedArray(Float64, 128)
    esh = CuStaticSharedArray(Float64, 128)
    qsh = CuStaticSharedArray(Int64, 128)
    tsh = CuStaticSharedArray(Int32, 4)
    tag = k + Int32(1)
    FULL = 0xffffffff
    @inbounds begin
        if lane == 0
            tsh[w + 1] = CUDA.atomic_add!(pointer(counters, Int(k) + 1), Int32(1))
        end
        sync_warp()
        g = Int(tsh[w + 1])
        base = g * 32
        if base >= n
            return nothing
        end
        r = base + lane
        active = r < n
        rs = Int64(0)
        dpos = Int64(0)
        q = Int64(0)
        rhs = 0.0
        if active
            rs = row_ptr[r + 1]
            dpos = row_ptr[r + 2] - 1
            q = dpos
            while q > rs && Int(col_idx[q]) >= base
                q -= 1
            end
            rhs = b[r + 1]
            if r % 4 == 0
                j = r ÷ 4
                rhs = rhs + 0.5 * z[Int(k) * m + j + 1]
                if k > 0
                    pv = xs[(Int(k) - 1) * m + (m - 1 - j) + 1]
                    rhs = rhs + 0.5 * Float64((pv > 0.0) - (pv < 0.0))
                end
            end
        end
        s = 0.0
        islong = (q - rs) > 32
        # short rows: per-thread external part
        if active && !islong
            lastg = -1
            p = rs
            while p < q
                c = Int(col_idx[p + 1])
                gc = c >> 5
                if gc != lastg
                    while CUDA.atomic_add!(pointer(gflag, gc + 1), Int32(0)) < tag
                    end
                    CUDA.threadfence()
                    lastg = gc
                end
                s += val[p + 1] * x[c + 1]
                p += 1
            end
        end
        # long rows: warp-cooperative external part
        lmask = vote_ballot_sync(FULL, active && islong)
        qsh[tid + 1] = q
        sync_warp()
        while lmask != 0x00000000
            ld = Int(trailing_zeros(lmask))
            lr = base + ld
            lrs = row_ptr[lr + 1]
            lq = qsh[w * 32 + ld + 1]
            t = 0.0
            lg = -1
            p = lrs + lane
            while p < lq
                c = Int(col_idx[p + 1])
                gc = c >> 5
                if gc != lg
                    while CUDA.atomic_add!(pointer(gflag, gc + 1), Int32(0)) < tag
                    end
                    CUDA.threadfence()
                    lg = gc
                end
                t += val[p + 1] * x[c + 1]
                p += 32
            end
            off = 16
            while off > 0
                t += shfl_down_sync(FULL, t, off)
                off ÷= 2
            end
            if lane == 0
                esh[w * 32 + ld + 1] = t
            end
            sync_warp()
            lmask &= lmask - 0x00000001
        end
        sync_warp()
        if active && islong
            s = esh[tid + 1]
        end
        # internal resolution within the group of 32 rows
        done = !active
        p = q
        xi = 0.0
        while true
            dmask = vote_ballot_sync(FULL, done)
            if dmask == FULL
                break
            end
            if !done
                while p < dpos
                    c = Int(col_idx[p + 1]) - base
                    if (dmask >> c) & 0x00000001 == 0x00000000
                        break
                    end
                    s += val[p + 1] * xsh[w * 32 + c + 1]
                    p += 1
                end
                if p == dpos
                    xi = (rhs - s) / val[dpos + 1]
                    xsh[tid + 1] = xi
                    done = true
                end
            end
            sync_warp()
        end
        if active
            x[r + 1] = xi
            if r % 4 == 0
                xs[Int(k) * m + r ÷ 4 + 1] = xi
            end
            CUDA.threadfence()
        end
        sync_warp()
        if lane == 0
            CUDA.threadfence()
            CUDA.atomic_xchg!(pointer(gflag, g + 1), tag)
        end
    end
    return nothing
end

function sptrsv!(row_ptr, col_idx, val, b, z, n, R, x, xs)
    n = Int(n)
    R = Int(R)
    m = (n + 3) ÷ 4
    ng = cld(n, 32)
    gflag = _GFLAG[]
    if gflag === nothing || length(gflag) < ng
        gflag = CUDA.zeros(Int32, max(ng, 1))
        _GFLAG[] = gflag
    end
    cnt = _CNT[]
    if cnt === nothing || length(cnt) < R
        cnt = CUDA.zeros(Int32, max(R, 64))
        _CNT[] = cnt
    end
    fill!(gflag, Int32(0))
    fill!(cnt, Int32(0))
    threads = 128
    blocks = cld(ng, 4)
    for k in 0:R-1
        @cuda threads=threads blocks=blocks step_kernel!(row_ptr, col_idx, val, b, z, x, xs,
                                                         gflag, cnt, n, m, Int32(k))
    end
    return nothing
end
