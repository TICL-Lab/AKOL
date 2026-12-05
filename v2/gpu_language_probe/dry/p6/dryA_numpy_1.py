# Dry-run "candidate": sort particles by cell first (a different summation
# order; must still pass the order-aware rule and the exact family).
import numpy as np


def deposit(cell, fx, fy, fz, q, rho, npart, nx, ny, nz):
    o = np.argsort(cell, kind="stable")
    c = cell[o].astype(np.int64); fx, fy, fz, q = fx[o], fy[o], fz[o], q[o]
    ix, r = c % nx, c // nx
    iy, iz = r % ny, r // ny
    idx, val = [], []
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                idx.append((ix + dx) % nx + nx * (((iy + dy) % ny) + ny * ((iz + dz) % nz)))
                val.append((fx if dx else 1.0 - fx) * (fy if dy else 1.0 - fy) * (fz if dz else 1.0 - fz) * q)
    rho[:] = np.bincount(np.concatenate(idx), weights=np.concatenate(val), minlength=nx * ny * nz)
