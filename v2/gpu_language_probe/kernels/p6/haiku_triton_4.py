# Cloud-in-cell charge deposition (Triton, float64).
# Mesh zeroed with a library call; one lane per particle adds q*w to its eight
# cells with relaxed float64 atomic adds (any order is allowed by the spec).
import torch
import triton
import triton.language as tl


@triton.jit
def _deposit_particles(cell_ptr, fx_ptr, fy_ptr, fz_ptr, q_ptr, rho_ptr, npart, nx, ny, nz,
                       BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = p < npart
    c = tl.load(cell_ptr + p, mask=m, other=0)
    c = c.to(tl.int32)
    ix = c % nx
    r = c // nx
    iy = r % ny
    iz = r // ny
    jx = ix + 1
    jx = tl.where(jx >= nx, 0, jx)
    jy = iy + 1
    jy = tl.where(jy >= ny, 0, jy)
    jz = iz + 1
    jz = tl.where(jz >= nz, 0, jz)

    wx1 = tl.load(fx_ptr + p, mask=m, other=0.0)
    wy1 = tl.load(fy_ptr + p, mask=m, other=0.0)
    wz1 = tl.load(fz_ptr + p, mask=m, other=0.0)
    wx0 = 1.0 - wx1
    wy0 = 1.0 - wy1
    wz0 = 1.0 - wz1
    qp = tl.load(q_ptr + p, mask=m, other=0.0)

    rowA = nx * (iy + ny * iz)
    rowB = nx * (jy + ny * iz)
    rowC = nx * (iy + ny * jz)
    rowD = nx * (jy + ny * jz)

    tl.atomic_add(rho_ptr + (ix + rowA), qp * wx0 * wy0 * wz0, mask=m, sem="relaxed")
    tl.atomic_add(rho_ptr + (jx + rowA), qp * wx1 * wy0 * wz0, mask=m, sem="relaxed")
    tl.atomic_add(rho_ptr + (ix + rowB), qp * wx0 * wy1 * wz0, mask=m, sem="relaxed")
    tl.atomic_add(rho_ptr + (jx + rowB), qp * wx1 * wy1 * wz0, mask=m, sem="relaxed")
    tl.atomic_add(rho_ptr + (ix + rowC), qp * wx0 * wy0 * wz1, mask=m, sem="relaxed")
    tl.atomic_add(rho_ptr + (jx + rowC), qp * wx1 * wy0 * wz1, mask=m, sem="relaxed")
    tl.atomic_add(rho_ptr + (ix + rowD), qp * wx0 * wy1 * wz1, mask=m, sem="relaxed")
    tl.atomic_add(rho_ptr + (jx + rowD), qp * wx1 * wy1 * wz1, mask=m, sem="relaxed")


def deposit(cell, fx, fy, fz, q, rho, npart, nx, ny, nz):
    ncell = nx * ny * nz
    rho[:ncell].zero_()
    if npart > 0:
        BLOCK = 128
        grid = (triton.cdiv(npart, BLOCK),)
        _deposit_particles[grid](cell, fx, fy, fz, q, rho, npart, nx, ny, nz, BLOCK=BLOCK)
