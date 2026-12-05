# Dry-run "candidate" (plain Julia): particles in reverse order (another
# summation order; must pass).
function deposit!(cell, fx, fy, fz, q, rho, npart, nx, ny, nz)
    fill!(rho, 0.0)
    @inbounds for p in npart:-1:1
        c = Int(cell[p]); ix = c % nx; r = c ÷ nx; iy = r % ny; iz = r ÷ ny
        for dz in 0:1, dy in 0:1, dx in 0:1
            w = (dx == 1 ? fx[p] : 1.0 - fx[p]) * (dy == 1 ? fy[p] : 1.0 - fy[p]) * (dz == 1 ? fz[p] : 1.0 - fz[p])
            rho[(ix + dx) % nx + nx * (((iy + dy) % ny) + ny * ((iz + dz) % nz)) + 1] += q[p] * w
        end
    end
    return nothing
end
