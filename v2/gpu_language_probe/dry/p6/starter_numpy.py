# Dry-run stand-in for a P6 kernel (CPU, numpy): same interface as the GPU
# files, arrays are numpy. Eight bincounts, one per corner.
import numpy as np


def deposit(cell, fx, fy, fz, q, rho, npart, nx, ny, nz):
    c = cell.astype(np.int64)
    ix, r = c % nx, c // nx
    iy, iz = r % ny, r // ny
    acc = np.zeros(nx * ny * nz)
    for dz in (0, 1):
        wz = fz if dz else 1.0 - fz
        jz = (iz + dz) % nz
        for dy in (0, 1):
            wy = fy if dy else 1.0 - fy
            jy = (iy + dy) % ny
            for dx in (0, 1):
                wx = fx if dx else 1.0 - fx
                jx = (ix + dx) % nx
                acc += np.bincount(jx + nx * (jy + ny * jz), weights=q * wx * wy * wz, minlength=acc.size)
    rho[:] = acc
