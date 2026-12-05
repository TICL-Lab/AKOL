using CUDA

const _SCR = Ref{Any}(nothing)
const _CNT = Ref{Any}(nothing)

const SENT = 0x7ff80000deadbeef
const SENTF = reinterpret(Float64, SENT)
const FULLM = 0xffffffff

@inline function vload(a::UInt64)
    Base.llvmcall("""%r = call i64 asm sideeffect "ld.volatile.u64 \$0, [\$1];", "=l,l"(i64 %0)
    ret i64 %r""", UInt64, Tuple{UInt64}, a)
end

@inline function waitx(xaddr::UInt64, c::Int32)
    a = xaddr + ((c % UInt64) << 3)
    v = vload(a)
    while v == SENT
        v = vload(a)
    end
    return reinterpret(Float64, v)
end

function clear_kernel!(a, n::Int)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= n
        @inbounds a[i] = SENTF
    end
    return nothing
end

function step_kernel!(row_ptr, col_idx, val, b, z, cur, nxt, xs, counters, xaddr::UInt64,
                      n::Int, m::Int, k::Int, ngroups::Int, clearnext::Bool)
    xg = CuStaticSharedArray(Float64, 256)
    tid = Int(threadIdx().x) - 1
    lane = tid % 32
    wib = tid ÷ 32
    @inbounds while true
        g = Int32(0)
        if lane == 0
            g = CUDA.atomic_add!(pointer(counters, k + 1), Int32(1))
        end
        g = shfl_sync(FULLM, g, 1)
        if Int(g) >= ngroups
            break
        end
        base = Int(g) * 32
        r = base + lane
        valid = r < n
        start = 0
        pin = 0
        diag = 0
        s = 0.0
        rhs = 0.0
        dv = 1.0
        if valid
            start = Int(row_ptr[r + 1]) + 1
            diag = Int(row_ptr[r + 2])
            pin = diag
            while pin > start && Int(col_idx[pin - 1]) >= base
                pin -= 1
            end
            rhs = b[r + 1]
            if r % 4 == 0
                j = r ÷ 4
                rhs = rhs + 0.5 * z[k * m + j + 1]
                if k > 0
                    pv = xs[(k - 1) * m + (m - 1 - j) + 1]
                    rhs = rhs + 0.5 * Float64((pv > 0.0) - (pv < 0.0))
                end
            end
            dv = val[diag]
            if clearnext
                nxt[r + 1] = SENTF
            end
        end
        islong = valid && (pin - start) > 32
        if valid && !islong
            p = start
            while p + 3 < pin
                c1 = col_idx[p]; c2 = col_idx[p + 1]; c3 = col_idx[p + 2]; c4 = col_idx[p + 3]
                w1 = val[p]; w2 = val[p + 1]; w3 = val[p + 2]; w4 = val[p + 3]
                a1 = xaddr + ((c1 % UInt64) << 3)
                a2 = xaddr + ((c2 % UInt64) << 3)
                a3 = xaddr + ((c3 % UInt64) << 3)
                a4 = xaddr + ((c4 % UInt64) << 3)
                v1 = vload(a1); v2 = vload(a2); v3 = vload(a3); v4 = vload(a4)
                while v1 == SENT
                    v1 = vload(a1)
                end
                while v2 == SENT
                    v2 = vload(a2)
                end
                while v3 == SENT
                    v3 = vload(a3)
                end
                while v4 == SENT
                    v4 = vload(a4)
                end
                s += w1 * reinterpret(Float64, v1)
                s += w2 * reinterpret(Float64, v2)
                s += w3 * reinterpret(Float64, v3)
                s += w4 * reinterpret(Float64, v4)
                p += 4
            end
            while p < pin
                c = col_idx[p]
                s += val[p] * waitx(xaddr, c)
                p += 1
            end
        end
        lm = vote_ballot_sync(FULLM, islong)
        while lm != 0x00000000
            t = trailing_zeros(lm)
            lm &= lm - UInt32(1)
            ts = shfl_sync(FULLM, start, t + 1)
            tp = shfl_sync(FULLM, pin, t + 1)
            acc = 0.0
            p = ts + lane
            while p < tp
                c = col_idx[p]
                acc += val[p] * waitx(xaddr, c)
                p += 32
            end
            acc += shfl_xor_sync(FULLM, acc, 16)
            acc += shfl_xor_sync(FULLM, acc, 8)
            acc += shfl_xor_sync(FULLM, acc, 4)
            acc += shfl_xor_sync(FULLM, acc, 2)
            acc += shfl_xor_sync(FULLM, acc, 1)
            if lane == t
                s = acc
            end
        end
        # intra-group waves
        mydone = !valid
        q = pin
        nc = (valid && q < diag) ? (Int(col_idx[q]) - base) : 32
        while true
            sync_warp()
            done = vote_ballot_sync(FULLM, mydone)
            if done == FULLM
                break
            end
            if !mydone
                while nc < 32 && ((done >> nc) & 0x00000001) != 0x00000000
                    s += val[q] * xg[wib * 32 + nc + 1]
                    q += 1
                    nc = q < diag ? (Int(col_idx[q]) - base) : 32
                end
                if nc >= 32
                    xi = (rhs - s) / dv
                    xg[wib * 32 + lane + 1] = xi
                    cur[r + 1] = xi
                    if r % 4 == 0
                        xs[k * m + (r ÷ 4) + 1] = xi
                    end
                    mydone = true
                end
            end
        end
        sync_warp()
    end
    return nothing
end

function sptrsv!(row_ptr, col_idx, val, b, z, n, R, x, xs)
    n = Int(n)
    R = Int(R)
    (n <= 0 || R <= 0) && return nothing
    m = (n + 3) ÷ 4
    scr = _SCR[]
    if scr === nothing || length(scr) < n
        scr = CuArray{Float64}(undef, max(n, 1))
        _SCR[] = scr
    end
    cnt = _CNT[]
    if cnt === nothing || length(cnt) < R
        cnt = CuArray{Int32}(undef, max(R, 64))
        _CNT[] = cnt
    end
    fill!(cnt, Int32(0))
    ngroups = cld(n, 32)
    cur0 = ((R - 1) % 2 == 0) ? x : scr
    @cuda threads=256 blocks=cld(n, 256) clear_kernel!(cur0, n)
    blocks = min(cld(ngroups, 8), 160)
    for k in 0:R-1
        if (R - 1 - k) % 2 == 0
            cur = x; nxt = scr
        else
            cur = scr; nxt = x
        end
        xaddr = UInt64(UInt(pointer(cur)))
        @cuda threads=256 blocks=blocks step_kernel!(row_ptr, col_idx, val, b, z, cur, nxt, xs, cnt,
                                                     xaddr, n, m, k, ngroups, k < R - 1)
    end
    return nothing
end
