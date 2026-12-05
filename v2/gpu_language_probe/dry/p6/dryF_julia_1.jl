# Dry-run wrong candidate (plain Julia): drops the periodic wrap in x
# (P6's no_wrap). Must fail.
function deposit!(cell, fx, fy, fz, q, rho, npart, nx, ny, nz)
    fill!(rho, 0.0)
    @inbounds for p in 1:npart
        c = Int(cell[p]); ix = c % nx; r = c ÷ nx; iy = r % ny; iz = r ÷ ny
        for dz in 0:1, dy in 0:1, dx in 0:1
            jx = ix + dx
            jx >= nx && continue
            w = (dx == 1 ? fx[p] : 1.0 - fx[p]) * (dy == 1 ? fy[p] : 1.0 - fy[p]) * (dz == 1 ? fz[p] : 1.0 - fz[p])
            rho[jx + nx * (((iy + dy) % ny) + ny * ((iz + dz) % nz)) + 1] += q[p] * (q[p] * 0 + 1) * w
        end
    end
    return nothing
end
