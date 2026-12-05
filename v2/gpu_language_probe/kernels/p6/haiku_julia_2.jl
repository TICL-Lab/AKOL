using CUDA

function deposit_kernel!(cell, fx, fy, fz, q, rho, npart::Int32, nx::Int32, ny::Int32, nz::Int32)
    p = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if p <= npart
        @inbounds begin
            c = cell[p]                       # 0-based linear cell index
            ix = c % nx; r = c ÷ nx
            iy = r % ny; iz = r ÷ ny
            jx = (ix + Int32(1)) % nx; jy = (iy + Int32(1)) % ny; jz = (iz + Int32(1)) % nz
            wx1 = fx[p]; wy1 = fy[p]; wz1 = fz[p]
            wx0 = 1.0 - wx1; wy0 = 1.0 - wy1; wz0 = 1.0 - wz1
            qp = q[p]
            o = Int32(1)                      # Julia arrays are 1-based
            CUDA.@atomic rho[ix + nx * (iy + ny * iz) + o] += qp * wx0 * wy0 * wz0
            CUDA.@atomic rho[jx + nx * (iy + ny * iz) + o] += qp * wx1 * wy0 * wz0
            CUDA.@atomic rho[ix + nx * (jy + ny * iz) + o] += qp * wx0 * wy1 * wz0
            CUDA.@atomic rho[jx + nx * (jy + ny * iz) + o] += qp * wx1 * wy1 * wz0
            CUDA.@atomic rho[ix + nx * (iy + ny * jz) + o] += qp * wx0 * wy0 * wz1
            CUDA.@atomic rho[jx + nx * (iy + ny * jz) + o] += qp * wx1 * wy0 * wz1
            CUDA.@atomic rho[ix + nx * (jy + ny * jz) + o] += qp * wx0 * wy1 * wz1
            CUDA.@atomic rho[jx + nx * (jy + ny * jz) + o] += qp * wx1 * wy1 * wz1
        end
    end
    return nothing
end

function deposit!(cell, fx, fy, fz, q, rho, npart, nx, ny, nz)
    threads = 256
    fill!(rho, 0.0)
    if npart > 0
        # Sort particles by base cell so that neighbouring threads touch
        # neighbouring mesh cells (better cache locality for the atomics).
        perm = sortperm(cell)
        cs = cell[perm]
        fxs = fx[perm]
        fys = fy[perm]
        fzs = fz[perm]
        qs = q[perm]
        @cuda threads=threads blocks=cld(npart, threads) deposit_kernel!(cs, fxs, fys, fzs, qs, rho,
            Int32(npart), Int32(nx), Int32(ny), Int32(nz))
    end
    return nothing
end
