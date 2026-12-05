# Starter (P6, CUDA.jl): statements 1 and 2 as written. One kernel zeroes the
# mesh, then one thread per particle adds its charge times the eight
# trilinear weights into the mesh with Float64 atomic adds.
# Correct and simple; this is the file to make fast.
using CUDA

function zero_mesh_kernel!(rho, ncell::Int32)
    c = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if c <= ncell
        @inbounds rho[c] = 0.0
    end
    return nothing
end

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
    ncell = Int32(nx * ny * nz)
    @cuda threads=threads blocks=cld(ncell, threads) zero_mesh_kernel!(rho, ncell)
    if npart > 0
        @cuda threads=threads blocks=cld(npart, threads) deposit_kernel!(cell, fx, fy, fz, q, rho,
            Int32(npart), Int32(nx), Int32(ny), Int32(nz))
    end
    return nothing
end
