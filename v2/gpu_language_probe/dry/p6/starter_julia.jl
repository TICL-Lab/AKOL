# Dry-run stand-in (plain Julia on the CPU, child.jl with LANGPROBE_JL_CPU=1):
# same interface as the CUDA.jl files, arrays are Vectors.
function deposit!(cell, fx, fy, fz, q, rho, npart, nx, ny, nz)
    fill!(rho, 0.0)
    @inbounds for p in 1:npart
        c = Int(cell[p]); ix = c % nx; r = c ÷ nx; iy = r % ny; iz = r ÷ ny
        jx = (ix + 1) % nx; jy = (iy + 1) % ny; jz = (iz + 1) % nz
        wx1, wy1, wz1 = fx[p], fy[p], fz[p]; wx0, wy0, wz0 = 1.0 - wx1, 1.0 - wy1, 1.0 - wz1
        qp = q[p]
        rho[ix + nx * (iy + ny * iz) + 1] += qp * wx0 * wy0 * wz0
        rho[jx + nx * (iy + ny * iz) + 1] += qp * wx1 * wy0 * wz0
        rho[ix + nx * (jy + ny * iz) + 1] += qp * wx0 * wy1 * wz0
        rho[jx + nx * (jy + ny * iz) + 1] += qp * wx1 * wy1 * wz0
        rho[ix + nx * (iy + ny * jz) + 1] += qp * wx0 * wy0 * wz1
        rho[jx + nx * (iy + ny * jz) + 1] += qp * wx1 * wy0 * wz1
        rho[ix + nx * (jy + ny * jz) + 1] += qp * wx0 * wy1 * wz1
        rho[jx + nx * (jy + ny * jz) + 1] += qp * wx1 * wy1 * wz1
    end
    return nothing
end
