using CUDA

const _SCRATCH = Ref{Any}(nothing)
const SENT = 0x7ff8dead0badbeef          # NaN pattern = "not yet computed"
const SENTF = reinterpret(Float64, 0x7ff8dead0badbeef)
const FULL = 0xffffffff

@inline function spinx(buf, ci::Int)
    p = reinterpret(Core.LLVMPtr{UInt64,CUDA.AS.Global}, pointer(buf, ci))
    u = CUDA.atomic_add!(p, UInt64(0))
    while u == SENT
        u = CUDA.atomic_add!(p, UInt64(0))
    end
    return reinterpret(Float64, u)
end

@inline function fixx(v::Float64, c::Int, r0::Int, shm, sb::Int, buf)
    if reinterpret(UInt64, v) != SENT
        return v
    end
    if c >= r0
        return @inbounds shm[sb + (c - r0) + 1]
    end
    return spinx(buf, c + 1)
end

@inline function rhs_of(row::Int, b, z, xs, m::Int, k::Int)
    @inbounds begin
        r = b[row + 1]
        if row & 3 == 0
            j = row >> 2
            r += 0.5 * z[k * m + j + 1]
            if k > 0
                pv = xs[(k - 1) * m + (m - 1 - j) + 1]
                r += 0.5 * Float64((pv > 0.0) - (pv < 0.0))
            end
        end
        return r
    end
end

@inline function publish(buf, xs, row::Int, xi::Float64, m::Int, k::Int)
    @inbounds if row & 3 == 0
        xs[k * m + (row >> 2) + 1] = xi
    end
    p = reinterpret(Core.LLVMPtr{UInt64,CUDA.AS.Global}, pointer(buf, row + 1))
    CUDA.atomic_xchg!(p, reinterpret(UInt64, xi))
    return nothing
end

function fill_kernel!(buf, n::Int)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    while i <= n
        @inbounds buf[i] = SENTF
        i += stride
    end
    return nothing
end

function step_kernel!(row_ptr, col_idx, val, b, z, buf, nbuf, xs, n::Int, m::Int, k::Int, dofill::Bool)
    tid = Int(threadIdx().x) - 1
    lane = tid & 31
    wib = tid >> 5
    gw = (Int(blockIdx().x) - 1) * (Int(blockDim().x) >> 5) + wib
    r0 = gw * 4
    shm = CuStaticSharedArray(Float64, 32)
    sb = wib * 4
    if r0 >= n
        return nothing
    end
    @inbounds begin
        nrows = min(4, n - r0)
        if dofill && lane < nrows
            nbuf[r0 + lane + 1] = SENTF
        end
        rp0 = row_ptr[r0 + 1]
        rp1 = row_ptr[r0 + 2]
        rp2 = nrows >= 2 ? row_ptr[r0 + 3] : rp1
        rp3 = nrows >= 3 ? row_ptr[r0 + 4] : rp2
        rp4 = nrows >= 4 ? row_ptr[r0 + 5] : rp3
        maxlen = max(max(rp1 - rp0, rp2 - rp1), max(rp3 - rp2, rp4 - rp3))

        if maxlen > 48
            # sequential mode: whole warp per row
            for h in 0:nrows-1
                row = r0 + h
                st = h == 0 ? rp0 : h == 1 ? rp1 : h == 2 ? rp2 : rp3
                en = h == 0 ? rp1 : h == 1 ? rp2 : h == 2 ? rp3 : rp4
                dg = en - 1
                s = 0.0
                p = st + lane
                while p + 96 < dg
                    c1 = Int(col_idx[p + 1]); c2 = Int(col_idx[p + 33])
                    c3 = Int(col_idx[p + 65]); c4 = Int(col_idx[p + 97])
                    a1 = val[p + 1]; a2 = val[p + 33]; a3 = val[p + 65]; a4 = val[p + 97]
                    v1 = buf[c1 + 1]; v2 = buf[c2 + 1]; v3 = buf[c3 + 1]; v4 = buf[c4 + 1]
                    v1 = fixx(v1, c1, r0, shm, sb, buf)
                    v2 = fixx(v2, c2, r0, shm, sb, buf)
                    v3 = fixx(v3, c3, r0, shm, sb, buf)
                    v4 = fixx(v4, c4, r0, shm, sb, buf)
                    s += a1 * v1
                    s += a2 * v2
                    s += a3 * v3
                    s += a4 * v4
                    p += 128
                end
                while p < dg
                    c = Int(col_idx[p + 1])
                    a = val[p + 1]
                    v = fixx(buf[c + 1], c, r0, shm, sb, buf)
                    s += a * v
                    p += 32
                end
                s += CUDA.shfl_xor_sync(FULL, s, 16)
                s += CUDA.shfl_xor_sync(FULL, s, 8)
                s += CUDA.shfl_xor_sync(FULL, s, 4)
                s += CUDA.shfl_xor_sync(FULL, s, 2)
                s += CUDA.shfl_xor_sync(FULL, s, 1)
                if lane == 0
                    rhs = rhs_of(row, b, z, xs, m, k)
                    xi = (rhs - s) / val[en]
                    publish(buf, xs, row, xi, m, k)
                    shm[sb + h + 1] = xi
                end
                sync_warp()
            end
        else
            # 8 lanes per row, 4 rows per warp
            g = lane >> 3
            gl = lane & 7
            active = g < nrows
            st = g == 0 ? rp0 : g == 1 ? rp1 : g == 2 ? rp2 : rp3
            en = g == 0 ? rp1 : g == 1 ? rp2 : g == 2 ? rp3 : rp4
            row = r0 + g
            dg = en - 1
            p = st + gl
            s = 0.0
            rhs = 0.0
            if active && gl == 0
                rhs = rhs_of(row, b, z, xs, m, k)
            end
            done = !active
            retry = false
            donemask = UInt32(0)
            while true
                if !done
                    while p < dg
                        c = Int(col_idx[p + 1])
                        a = val[p + 1]
                        v = 0.0
                        if c >= r0
                            hh = c - r0
                            if (donemask >> hh) & 0x1 != 0
                                v = shm[sb + hh + 1]
                            else
                                break
                            end
                        else
                            if retry
                                pp = reinterpret(Core.LLVMPtr{UInt64,CUDA.AS.Global}, pointer(buf, c + 1))
                                v = reinterpret(Float64, CUDA.atomic_add!(pp, UInt64(0)))
                            else
                                v = buf[c + 1]
                            end
                            if reinterpret(UInt64, v) == SENT
                                retry = true
                                break
                            end
                            retry = false
                        end
                        s += a * v
                        p += 8
                    end
                end
                fin = done || (p >= dg)
                ball = vote_ballot_sync(FULL, fin)
                grpfin = ((ball >> (8 * g)) & 0x000000ff) == 0x000000ff
                newly = grpfin && !done
                if vote_any_sync(FULL, newly)
                    t = s
                    t += CUDA.shfl_xor_sync(FULL, t, 1)
                    t += CUDA.shfl_xor_sync(FULL, t, 2)
                    t += CUDA.shfl_xor_sync(FULL, t, 4)
                    if newly && gl == 0
                        xi = (rhs - t) / val[en]
                        publish(buf, xs, row, xi, m, k)
                        shm[sb + g + 1] = xi
                    end
                    sync_warp()
                    nb = vote_ballot_sync(FULL, newly && gl == 0)
                    donemask |= (nb & 0x00000001) | ((nb >> 7) & 0x00000002) |
                                ((nb >> 14) & 0x00000004) | ((nb >> 21) & 0x00000008)
                    done = done || newly
                end
                if vote_all_sync(FULL, done)
                    break
                end
            end
        end
    end
    return nothing
end

function sptrsv!(row_ptr, col_idx, val, b, z, n, R, x, xs)
    n = Int(n); R = Int(R)
    S = _SCRATCH[]
    if S === nothing || length(S) < n
        S = CuArray{Float64}(undef, max(n, 1))
        _SCRATCH[] = S
    end
    m = (n + 3) ÷ 4
    nw = cld(n, 4)
    threads = 256
    blocks = cld(nw, 8)
    bufof(k) = iseven(R - 1 - k) ? x : S
    fb = min(cld(n, 256), 4096)
    @cuda threads=256 blocks=fb fill_kernel!(bufof(0), n)
    for k in 0:R-1
        buf = bufof(k)
        dofill = k < R - 1
        nbuf = dofill ? bufof(k + 1) : S
        @cuda threads=threads blocks=blocks step_kernel!(row_ptr, col_idx, val, b, z, buf, nbuf, xs,
                                                         n, m, k, dofill)
    end
    return nothing
end
