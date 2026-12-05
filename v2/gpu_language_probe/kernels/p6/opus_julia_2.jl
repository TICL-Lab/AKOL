using CUDA

@inline function match_any_i32(mask::UInt32, v::Int32)
    return ccall("llvm.nvvm.match.any.sync.i32", llvmcall, UInt32, (UInt32, Int32), mask, v)
end

function dep_kernel!(cell, fx, fy, fz, q, rho, npart::Int32, nx::Int32, ny::Int32, nz::Int32)
    tid = threadIdx().x
    p = (blockIdx().x - Int32(1)) * blockDim().x + tid
    s = CuStaticSharedArray(Float64, (256, 8))
    valid = p <= npart
    c = Int32(-1)
    v1 = 0.0; v2 = 0.0; v3 = 0.0; v4 = 0.0
    v5 = 0.0; v6 = 0.0; v7 = 0.0; v8 = 0.0
    if valid
        @inbounds begin
            c = cell[p]
            wx1 = fx[p]; wy1 = fy[p]; wz1 = fz[p]
            qp = q[p]
        end
        wx0 = 1.0 - wx1; wy0 = 1.0 - wy1; wz0 = 1.0 - wz1
        a00 = qp * wz0 * wy0
        a10 = qp * wz0 * wy1
        a01 = qp * wz1 * wy0
        a11 = qp * wz1 * wy1
        v1 = a00 * wx0; v2 = a00 * wx1
        v3 = a10 * wx0; v4 = a10 * wx1
        v5 = a01 * wx0; v6 = a01 * wx1
        v7 = a11 * wx0; v8 = a11 * wx1
    end
    @inbounds begin
        s[tid, 1] = v1; s[tid, 2] = v2; s[tid, 3] = v3; s[tid, 4] = v4
        s[tid, 5] = v5; s[tid, 6] = v6; s[tid, 7] = v7; s[tid, 8] = v8
    end
    m = match_any_i32(0xffffffff, c)
    lane = (tid - Int32(1)) & Int32(31)
    own = UInt32(1) << lane
    sync_warp()
    if valid && (m & (own - UInt32(1))) == UInt32(0)
        if m != own
            base = tid - lane
            a1 = 0.0; a2 = 0.0; a3 = 0.0; a4 = 0.0
            a5 = 0.0; a6 = 0.0; a7 = 0.0; a8 = 0.0
            mm = m
            while mm != UInt32(0)
                j = Int32(trailing_zeros(mm))
                mm &= mm - UInt32(1)
                idx = base + j
                @inbounds begin
                    a1 += s[idx, 1]; a2 += s[idx, 2]; a3 += s[idx, 3]; a4 += s[idx, 4]
                    a5 += s[idx, 5]; a6 += s[idx, 6]; a7 += s[idx, 7]; a8 += s[idx, 8]
                end
            end
            v1 = a1; v2 = a2; v3 = a3; v4 = a4
            v5 = a5; v6 = a6; v7 = a7; v8 = a8
        end
        ix = c % nx; r = c ÷ nx
        iy = r % ny; iz = r ÷ ny
        jx = ix + Int32(1); jx = jx == nx ? Int32(0) : jx
        jy = iy + Int32(1); jy = jy == ny ? Int32(0) : jy
        jz = iz + Int32(1); jz = jz == nz ? Int32(0) : jz
        o = Int32(1)
        r00 = nx * (iy + ny * iz) + o
        r10 = nx * (jy + ny * iz) + o
        r01 = nx * (iy + ny * jz) + o
        r11 = nx * (jy + ny * jz) + o
        @inbounds begin
            CUDA.@atomic rho[ix + r00] += v1
            CUDA.@atomic rho[jx + r00] += v2
            CUDA.@atomic rho[ix + r10] += v3
            CUDA.@atomic rho[jx + r10] += v4
            CUDA.@atomic rho[ix + r01] += v5
            CUDA.@atomic rho[jx + r01] += v6
            CUDA.@atomic rho[ix + r11] += v7
            CUDA.@atomic rho[jx + r11] += v8
        end
    end
    return nothing
end

function deposit!(cell, fx, fy, fz, q, rho, npart, nx, ny, nz)
    fill!(rho, 0.0)
    if npart > 0
        threads = 256
        @cuda threads=threads blocks=cld(npart, threads) dep_kernel!(cell, fx, fy, fz, q, rho,
            Int32(npart), Int32(nx), Int32(ny), Int32(nz))
    end
    return nothing
end
