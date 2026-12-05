using CUDA

# Add the eight corner accumulators of one base cell to the mesh.
# Corner naming: a_xyz with bit x = 1 meaning ix+1 (jx), etc.
@inline function add8!(rho, ix::Int32, jx::Int32, iy::Int32, jy::Int32,
                       iz::Int32, jz::Int32, nx::Int32, ny::Int32,
                       a000::Float64, a100::Float64, a010::Float64, a110::Float64,
                       a001::Float64, a101::Float64, a011::Float64, a111::Float64)
    CUDA.@atomic rho[ix + nx * (iy + ny * iz) + Int32(1)] += a000
    CUDA.@atomic rho[jx + nx * (iy + ny * iz) + Int32(1)] += a100
    CUDA.@atomic rho[ix + nx * (jy + ny * iz) + Int32(1)] += a010
    CUDA.@atomic rho[jx + nx * (jy + ny * iz) + Int32(1)] += a110
    CUDA.@atomic rho[ix + nx * (iy + ny * jz) + Int32(1)] += a001
    CUDA.@atomic rho[jx + nx * (iy + ny * jz) + Int32(1)] += a101
    CUDA.@atomic rho[ix + nx * (jy + ny * jz) + Int32(1)] += a011
    CUDA.@atomic rho[jx + nx * (jy + ny * jz) + Int32(1)] += a111
    return nothing
end

# Each thread handles K consecutive particles of the cell-sorted order.
function deposit_sorted_kernel!(perm, cell, fx, fy, fz, q, rho,
                                npart::Int32, nx::Int32, ny::Int32, nz::Int32, K::Int32)
    t = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    start = (t - Int32(1)) * K + Int32(1)
    if start <= npart
        stop = min(start + K - Int32(1), npart)
        a000 = 0.0; a100 = 0.0; a010 = 0.0; a110 = 0.0
        a001 = 0.0; a101 = 0.0; a011 = 0.0; a111 = 0.0
        curc = Int32(-1)
        ix = Int32(0); jx = Int32(0); iy = Int32(0); jy = Int32(0)
        iz = Int32(0); jz = Int32(0)
        i = start
        @inbounds while i <= stop
            p = perm[i]
            c = cell[p]
            if c != curc
                if curc >= Int32(0)
                    add8!(rho, ix, jx, iy, jy, iz, jz, nx, ny,
                          a000, a100, a010, a110, a001, a101, a011, a111)
                end
                a000 = 0.0; a100 = 0.0; a010 = 0.0; a110 = 0.0
                a001 = 0.0; a101 = 0.0; a011 = 0.0; a111 = 0.0
                curc = c
                ix = c % nx
                r = c ÷ nx
                iy = r % ny
                iz = r ÷ ny
                jx = ix + Int32(1); if jx == nx; jx = Int32(0); end
                jy = iy + Int32(1); if jy == ny; jy = Int32(0); end
                jz = iz + Int32(1); if jz == nz; jz = Int32(0); end
            end
            wx1 = fx[p]; wy1 = fy[p]; wz1 = fz[p]
            wx0 = 1.0 - wx1; wy0 = 1.0 - wy1; wz0 = 1.0 - wz1
            qp = q[p]
            a000 += qp * wx0 * wy0 * wz0
            a100 += qp * wx1 * wy0 * wz0
            a010 += qp * wx0 * wy1 * wz0
            a110 += qp * wx1 * wy1 * wz0
            a001 += qp * wx0 * wy0 * wz1
            a101 += qp * wx1 * wy0 * wz1
            a011 += qp * wx0 * wy1 * wz1
            a111 += qp * wx1 * wy1 * wz1
            i += Int32(1)
        end
        if curc >= Int32(0)
            add8!(rho, ix, jx, iy, jy, iz, jz, nx, ny,
                  a000, a100, a010, a110, a001, a101, a011, a111)
        end
    end
    return nothing
end

function deposit!(cell, fx, fy, fz, q, rho, npart, nx, ny, nz)
    fill!(rho, 0.0)
    if npart > 0
        perm = sortperm(cell)
        K = 32
        nthreads = cld(npart, K)
        threads = 256
        @cuda threads=threads blocks=cld(nthreads, threads) deposit_sorted_kernel!(
            perm, cell, fx, fy, fz, q, rho,
            Int32(npart), Int32(nx), Int32(ny), Int32(nz), Int32(K))
    end
    return nothing
end
