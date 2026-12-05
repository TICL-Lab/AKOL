using CUDA

# Zero the mesh with a grid-stride loop (every cell is written).
function zero_mesh_kernel!(rho, ncell::Int32)
    bi = Int32(blockIdx().x) - Int32(1)
    ti = Int32(threadIdx().x) - Int32(1)
    c = bi * Int32(blockDim().x) + ti + Int32(1)
    stride = Int32(gridDim().x) * Int32(blockDim().x)
    while c <= ncell
        @inbounds rho[c] = 0.0
        c += stride
    end
    return nothing
end

# Grid-stride CIC deposit. Index arithmetic is kept in Int32 and wrap-around
# is done with compare/select instead of modulo.
function deposit_kernel!(cell, fx, fy, fz, q, rho, npart::Int32, nx::Int32, ny::Int32, nz::Int32)
    bi = Int32(blockIdx().x) - Int32(1)
    ti = Int32(threadIdx().x) - Int32(1)
    p = bi * Int32(blockDim().x) + ti + Int32(1)
    stride = Int32(gridDim().x) * Int32(blockDim().x)
    while p <= npart
        @inbounds begin
            c = cell[p]
            ix = c % nx
            r = c ÷ nx
            iy = r % ny
            iz = r ÷ ny
            jx = ix + Int32(1)
            if jx == nx
                jx = Int32(0)
            end
            jy = iy + Int32(1)
            if jy == ny
                jy = Int32(0)
            end
            jz = iz + Int32(1)
            if jz == nz
                jz = Int32(0)
            end

            wx1 = fx[p]; wy1 = fy[p]; wz1 = fz[p]
            wx0 = 1.0 - wx1; wy0 = 1.0 - wy1; wz0 = 1.0 - wz1
            qp = q[p]

            # partial products with the charge included
            qx0 = qp * wx0
            qx1 = qp * wx1
            qx0y0 = qx0 * wy0
            qx1y0 = qx1 * wy0
            qx0y1 = qx0 * wy1
            qx1y1 = qx1 * wy1

            rowA = nx * iy
            rowB = nx * jy
            zA = nx * ny * iz
            zB = nx * ny * jz

            # z = iz plane
            a = ix + rowA + zA + Int32(1)
            b = jx + rowA + zA + Int32(1)
            d = ix + rowB + zA + Int32(1)
            e = jx + rowB + zA + Int32(1)
            CUDA.@atomic rho[a] += qx0y0 * wz0
            CUDA.@atomic rho[b] += qx1y0 * wz0
            CUDA.@atomic rho[d] += qx0y1 * wz0
            CUDA.@atomic rho[e] += qx1y1 * wz0

            # z = jz plane
            a2 = ix + rowA + zB + Int32(1)
            b2 = jx + rowA + zB + Int32(1)
            d2 = ix + rowB + zB + Int32(1)
            e2 = jx + rowB + zB + Int32(1)
            CUDA.@atomic rho[a2] += qx0y0 * wz1
            CUDA.@atomic rho[b2] += qx1y0 * wz1
            CUDA.@atomic rho[d2] += qx0y1 * wz1
            CUDA.@atomic rho[e2] += qx1y1 * wz1
        end
        p += stride
    end
    return nothing
end

function deposit!(cell, fx, fy, fz, q, rho, npart, nx, ny, nz)
    threads = 256
    ncell = Int32(nx * ny * nz)
    @cuda threads=threads blocks=cld(Int(ncell), threads) zero_mesh_kernel!(rho, ncell)
    if npart > 0
        @cuda threads=threads blocks=cld(npart, threads) deposit_kernel!(cell, fx, fy, fz, q, rho,
            Int32(npart), Int32(nx), Int32(ny), Int32(nz))
    end
    return nothing
end
