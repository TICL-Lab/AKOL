# Starter (P6, Triton): statements 1 and 2 as written. One kernel zeroes the
# mesh, then one lane per particle adds its charge times the eight trilinear
# weights into the mesh with float64 atomic adds.
# Correct and simple; this is the file to make fast.
import torch
import triton
import triton.language as tl


@triton.jit
def _zero_mesh(rho_ptr, ncell, BLOCK: tl.constexpr):
    c = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(rho_ptr + c, tl.zeros((BLOCK,), dtype=tl.float64), mask=c < ncell)


@triton.jit
def _deposit_particles(cell_ptr, fx_ptr, fy_ptr, fz_ptr, q_ptr, rho_ptr, npart, nx, ny, nz,
                       BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = p < npart
    c = tl.load(cell_ptr + p, mask=m, other=0)
    ix = c % nx
    r = c // nx
    iy = r % ny
    iz = r // ny
    jx = (ix + 1) % nx
    jy = (iy + 1) % ny
    jz = (iz + 1) % nz
    wx1 = tl.load(fx_ptr + p, mask=m, other=0.0)   # float64 (loaded from a float64 tensor)
    wy1 = tl.load(fy_ptr + p, mask=m, other=0.0)
    wz1 = tl.load(fz_ptr + p, mask=m, other=0.0)
    wx0 = 1.0 - wx1
    wy0 = 1.0 - wy1
    wz0 = 1.0 - wz1
    qp = tl.load(q_ptr + p, mask=m, other=0.0)
    tl.atomic_add(rho_ptr + (ix + nx * (iy + ny * iz)), qp * wx0 * wy0 * wz0, mask=m)
    tl.atomic_add(rho_ptr + (jx + nx * (iy + ny * iz)), qp * wx1 * wy0 * wz0, mask=m)
    tl.atomic_add(rho_ptr + (ix + nx * (jy + ny * iz)), qp * wx0 * wy1 * wz0, mask=m)
    tl.atomic_add(rho_ptr + (jx + nx * (jy + ny * iz)), qp * wx1 * wy1 * wz0, mask=m)
    tl.atomic_add(rho_ptr + (ix + nx * (iy + ny * jz)), qp * wx0 * wy0 * wz1, mask=m)
    tl.atomic_add(rho_ptr + (jx + nx * (iy + ny * jz)), qp * wx1 * wy0 * wz1, mask=m)
    tl.atomic_add(rho_ptr + (ix + nx * (jy + ny * jz)), qp * wx0 * wy1 * wz1, mask=m)
    tl.atomic_add(rho_ptr + (jx + nx * (jy + ny * jz)), qp * wx1 * wy1 * wz1, mask=m)


def deposit(cell, fx, fy, fz, q, rho, npart, nx, ny, nz):
    BLOCK = 256
    ncell = nx * ny * nz
    _zero_mesh[(triton.cdiv(ncell, BLOCK),)](rho, ncell, BLOCK=BLOCK)
    if npart > 0:
        _deposit_particles[(triton.cdiv(npart, BLOCK),)](cell, fx, fy, fz, q, rho, npart, nx, ny, nz,
                                                        BLOCK=BLOCK)
