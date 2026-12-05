using CUDA

function zero_mesh_kernel!(rho, ncell::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    while i <= ncell
        @inbounds rho[i] = 0.0
        i += stride
    end
    return nothing
end

function deposit_kernel!(cell, fx, fy, fz, q, rho, npart::Int32, nx::Int32, ny::Int32, nz::Int32)
    tid = threadIdx().x - Int32(1)
    p = (blockIdx().x - Int32(1)) * blockDim().x + tid + Int32(1)
    lane = tid & Int32(31)
    wbase = tid & ~Int32(31)
    skey = CuStaticSharedArray(Int32, 256)
    sval = CuStaticSharedArray(Float64, (8, 256))
    FULL = 0xffffffff
    active = p <= npart
    key = Int32(-1)
    v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 0.0; v5 = 0.0; v6 = 0.0; v7 = 0.0; v8 = 0.0
    i1 = Int32(1); i2 = Int32(1); i3 = Int32(1); i4 = Int32(1)
    i5 = Int32(1); i6 = Int32(1); i7 = Int32(1); i8 = Int32(1)
    @inbounds if active
        c = cell[p]
        key = c
        ix = c % nx; r = c ÷ nx
        iy = r % ny; iz = r ÷ ny
        jx = ix + Int32(1); jx = jx == nx ? Int32(0) : jx
        jy = iy + Int32(1); jy = jy == ny ? Int32(0) : jy
        jz = iz + Int32(1); jz = jz == nz ? Int32(0) : jz
        wx1 = fx[p]; wy1 = fy[p]; wz1 = fz[p]
        wx0 = 1.0 - wx1; wy0 = 1.0 - wy1; wz0 = 1.0 - wz1
        qp = q[p]
        o = Int32(1)
        i1 = ix + nx * (iy + ny * iz) + o
        i2 = jx + nx * (iy + ny * iz) + o
        i3 = ix + nx * (jy + ny * iz) + o
        i4 = jx + nx * (jy + ny * iz) + o
        i5 = ix + nx * (iy + ny * jz) + o
        i6 = jx + nx * (iy + ny * jz) + o
        i7 = ix + nx * (jy + ny * jz) + o
        i8 = jx + nx * (jy + ny * jz) + o
        v1 = qp * wx0 * wy0 * wz0
        v2 = qp * wx1 * wy0 * wz0
        v3 = qp * wx0 * wy1 * wz0
        v4 = qp * wx1 * wy1 * wz0
        v5 = qp * wx0 * wy0 * wz1
        v6 = qp * wx1 * wy0 * wz1
        v7 = qp * wx0 * wy1 * wz1
        v8 = qp * wx1 * wy1 * wz1
    end
    @inbounds skey[tid + Int32(1)] = key
    sync_warp()
    unresolved = FULL
    group = UInt32(0)
    while unresolved != UInt32(0)
        l = Int32(trailing_zeros(unresolved))
        lk = @inbounds skey[wbase + l + Int32(1)]
        b = vote_ballot_sync(FULL, key == lk)
        if key == lk
            group = b
        end
        unresolved &= ~b
    end
    mybit = UInt32(1) << lane
    leader = Int32(trailing_zeros(group))
    nonsingle = vote_any_sync(FULL, group != mybit)
    if nonsingle
        s = group >> leader
        contig = (s & (s + UInt32(1))) == UInt32(0)
        if vote_all_sync(FULL, contig)
            for d in (Int32(1), Int32(2), Int32(4), Int32(8), Int32(16))
                t1 = shfl_down_sync(FULL, v1, d)
                t2 = shfl_down_sync(FULL, v2, d)
                t3 = shfl_down_sync(FULL, v3, d)
                t4 = shfl_down_sync(FULL, v4, d)
                t5 = shfl_down_sync(FULL, v5, d)
                t6 = shfl_down_sync(FULL, v6, d)
                t7 = shfl_down_sync(FULL, v7, d)
                t8 = shfl_down_sync(FULL, v8, d)
                src = lane + d
                ok = src < Int32(32) && ((group >> src) & UInt32(1)) != UInt32(0)
                if ok
                    v1 += t1; v2 += t2; v3 += t3; v4 += t4
                    v5 += t5; v6 += t6; v7 += t7; v8 += t8
                end
            end
        else
            col0 = tid + Int32(1)
            @inbounds begin
                sval[1, col0] = v1; sval[2, col0] = v2; sval[3, col0] = v3; sval[4, col0] = v4
                sval[5, col0] = v5; sval[6, col0] = v6; sval[7, col0] = v7; sval[8, col0] = v8
            end
            sync_warp()
            if lane == leader
                rem = group & ~mybit
                while rem != UInt32(0)
                    j = Int32(trailing_zeros(rem))
                    col = wbase + j + Int32(1)
                    @inbounds begin
                        v1 += sval[1, col]; v2 += sval[2, col]; v3 += sval[3, col]; v4 += sval[4, col]
                        v5 += sval[5, col]; v6 += sval[6, col]; v7 += sval[7, col]; v8 += sval[8, col]
                    end
                    rem &= rem - UInt32(1)
                end
            end
        end
    end
    if active && lane == leader
        @inbounds begin
            CUDA.@atomic rho[i1] += v1
            CUDA.@atomic rho[i2] += v2
            CUDA.@atomic rho[i3] += v3
            CUDA.@atomic rho[i4] += v4
            CUDA.@atomic rho[i5] += v5
            CUDA.@atomic rho[i6] += v6
            CUDA.@atomic rho[i7] += v7
            CUDA.@atomic rho[i8] += v8
        end
    end
    return nothing
end

function deposit!(cell, fx, fy, fz, q, rho, npart, nx, ny, nz)
    threads = 256
    ncell = Int32(nx * ny * nz)
    zblocks = min(cld(Int(ncell), threads), 40 * 32)
    @cuda threads=threads blocks=zblocks zero_mesh_kernel!(rho, ncell)
    if npart > 0
        @cuda threads=threads blocks=cld(npart, threads) deposit_kernel!(cell, fx, fy, fz, q, rho,
            Int32(npart), Int32(nx), Int32(ny), Int32(nz))
    end
    return nothing
end
