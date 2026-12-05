using CUDA

function deposit_kernel!(cell, fx, fy, fz, q, rho, npart::Int32, nx::Int32, ny::Int32, nz::Int32)
    buf = CuStaticSharedArray(Float64, 2048)
    tid = threadIdx().x
    lane = (tid - Int32(1)) & Int32(31)
    wbase = ((tid - Int32(1)) >> Int32(5)) * Int32(256)
    p = (blockIdx().x - Int32(1)) * blockDim().x + tid
    active = p <= npart
    @inbounds begin
        c = active ? cell[p] : Int32(-1)
        wx1 = 0.0; wy1 = 0.0; wz1 = 0.0; qp = 0.0
        if active
            wx1 = fx[p]; wy1 = fy[p]; wz1 = fz[p]; qp = q[p]
        end
        wx0 = 1.0 - wx1; wy0 = 1.0 - wy1; wz0 = 1.0 - wz1
        a0 = qp * wx0; a1 = qp * wx1
        b00 = a0 * wy0; b10 = a1 * wy0; b01 = a0 * wy1; b11 = a1 * wy1
        v0 = b00 * wz0; v1 = b10 * wz0; v2 = b01 * wz0; v3 = b11 * wz0
        v4 = b00 * wz1; v5 = b10 * wz1; v6 = b01 * wz1; v7 = b11 * wz1

        m = CUDA.match_any_sync(0xffffffff, c)
        if active
            o = wbase + lane + Int32(1)
            buf[o] = v0
            buf[o + Int32(32)] = v1
            buf[o + Int32(64)] = v2
            buf[o + Int32(96)] = v3
            buf[o + Int32(128)] = v4
            buf[o + Int32(160)] = v5
            buf[o + Int32(192)] = v6
            buf[o + Int32(224)] = v7
        end
        CUDA.sync_warp()
        if active
            ix = c % nx; rr = c ÷ nx
            iy = rr % ny; iz = rr ÷ ny
            jx = ix + Int32(1); jx = jx == nx ? Int32(0) : jx
            jy = iy + Int32(1); jy = jy == ny ? Int32(0) : jy
            jz = iz + Int32(1); jz = jz == nz ? Int32(0) : jz
            g = Int32(count_ones(m))
            if g == Int32(1)
                one = Int32(1)
                CUDA.@atomic rho[ix + nx * (iy + ny * iz) + one] += v0
                CUDA.@atomic rho[jx + nx * (iy + ny * iz) + one] += v1
                CUDA.@atomic rho[ix + nx * (jy + ny * iz) + one] += v2
                CUDA.@atomic rho[jx + nx * (jy + ny * iz) + one] += v3
                CUDA.@atomic rho[ix + nx * (iy + ny * jz) + one] += v4
                CUDA.@atomic rho[jx + nx * (iy + ny * jz) + one] += v5
                CUDA.@atomic rho[ix + nx * (jy + ny * jz) + one] += v6
                CUDA.@atomic rho[jx + nx * (jy + ny * jz) + one] += v7
            else
                r = Int32(count_ones(m & ((UInt32(1) << UInt32(lane)) - UInt32(1))))
                k = r
                while k < Int32(8)
                    s = 0.0
                    mm = m
                    kb = wbase + k * Int32(32) + Int32(1)
                    while mm != UInt32(0)
                        src = Int32(trailing_zeros(mm))
                        s += buf[kb + src]
                        mm &= mm - UInt32(1)
                    end
                    xx = (k & Int32(1)) != Int32(0) ? jx : ix
                    yy = (k & Int32(2)) != Int32(0) ? jy : iy
                    zz = (k & Int32(4)) != Int32(0) ? jz : iz
                    CUDA.@atomic rho[xx + nx * (yy + ny * zz) + Int32(1)] += s
                    k += g
                end
            end
        end
    end
    return nothing
end

function deposit!(cell, fx, fy, fz, q, rho, npart, nx, ny, nz)
    fill!(rho, 0.0)
    if npart > 0
        threads = 256
        @cuda threads=threads blocks=cld(npart, threads) deposit_kernel!(cell, fx, fy, fz, q, rho,
            Int32(npart), Int32(nx), Int32(ny), Int32(nz))
    end
    return nothing
end
