# CIC charge deposition: sort particles by cell, accumulate runs of equal cell
# in registers, flush each run with 8 Float64 atomics.
using CUDA

const KCH = 16   # sorted particles handled per thread

function zero_mesh_kernel!(rho, ncell::Int32)
    c = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if c <= ncell
        @inbounds rho[c] = 0.0
    end
    return nothing
end

@inline function flush_cell!(rho, c::Int32, nx::Int32, ny::Int32, nz::Int32,
                             a000, a100, a010, a110, a001, a101, a011, a111)
    ix = c % nx
    r = c ÷ nx
    iy = r % ny
    iz = r ÷ ny
    jx = ix + Int32(1); if jx == nx; jx = Int32(0); end
    jy = iy + Int32(1); if jy == ny; jy = Int32(0); end
    jz = iz + Int32(1); if jz == nz; jz = Int32(0); end
    o = Int32(1)
    @inbounds begin
        CUDA.@atomic rho[ix + nx * (iy + ny * iz) + o] += a000
        CUDA.@atomic rho[jx + nx * (iy + ny * iz) + o] += a100
        CUDA.@atomic rho[ix + nx * (jy + ny * iz) + o] += a010
        CUDA.@atomic rho[jx + nx * (jy + ny * iz) + o] += a110
        CUDA.@atomic rho[ix + nx * (iy + ny * jz) + o] += a001
        CUDA.@atomic rho[jx + nx * (iy + ny * jz) + o] += a101
        CUDA.@atomic rho[ix + nx * (jy + ny * jz) + o] += a011
        CUDA.@atomic rho[jx + nx * (jy + ny * jz) + o] += a111
    end
    return nothing
end

function deposit_sorted_kernel!(perm, ck, fx, fy, fz, q, rho,
                                npart::Int32, nx::Int32, ny::Int32, nz::Int32)
    t = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    s0 = (t - Int32(1)) * Int32(KCH) + Int32(1)
    if s0 <= npart
        s1 = min(s0 + Int32(KCH) - Int32(1), npart)
        @inbounds begin
            cc = ck[s0]
            a000 = 0.0; a100 = 0.0; a010 = 0.0; a110 = 0.0
            a001 = 0.0; a101 = 0.0; a011 = 0.0; a111 = 0.0
            s = s0
            while s <= s1
                c = ck[s]
                if c != cc
                    flush_cell!(rho, cc, nx, ny, nz,
                                a000, a100, a010, a110, a001, a101, a011, a111)
                    a000 = 0.0; a100 = 0.0; a010 = 0.0; a110 = 0.0
                    a001 = 0.0; a101 = 0.0; a011 = 0.0; a111 = 0.0
                    cc = c
                end
                p = perm[s]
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
                s += Int32(1)
            end
            flush_cell!(rho, cc, nx, ny, nz,
                        a000, a100, a010, a110, a001, a101, a011, a111)
        end
    end
    return nothing
end

function deposit!(cell, fx, fy, fz, q, rho, npart, nx, ny, nz)
    threads = 256
    ncell = Int32(nx * ny * nz)
    @cuda threads=threads blocks=cld(ncell, threads) zero_mesh_kernel!(rho, ncell)
    if npart > 0
        perm = sortperm(cell)
        ck = cell[perm]
        nwork = cld(npart, KCH)
        @cuda threads=threads blocks=cld(nwork, threads) deposit_sorted_kernel!(
            perm, ck, fx, fy, fz, q, rho,
            Int32(npart), Int32(nx), Int32(ny), Int32(nz))
    end
    return nothing
end
