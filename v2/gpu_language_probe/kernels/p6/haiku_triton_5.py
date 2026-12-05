# CIC charge deposition on a periodic 3D mesh (Triton, float64).
# Zeroing uses torch's fill; one kernel spreads each particle's charge to its
# eight corners with float64 atomic adds. Index math is int32 (mesh indices
# are below 7.1M), and the weights are computed once per particle.
import torch
import triton
import triton.language as tl


@triton.jit
def _deposit_particles(cell_ptr, fx_ptr, fy_ptr, fz_ptr, q_ptr, rho_ptr,
                       npart, nx, ny, nz,
                       BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = p < npart
    c = tl.load(cell_ptr + p, mask=m, other=0)
    ix = c % nx
    r = c // nx
    iy = r % ny
    iz = r // ny
    jx = ix + 1
    jx = tl.where(jx == nx, 0, jx)
    jy = iy + 1
    jy = tl.where(jy == ny, 0, jy)
    jz = iz + 1
    jz = tl.where(jz == nz, 0, jz)

    wx1 = tl.load(fx_ptr + p, mask=m, other=0.0)
    wy1 = tl.load(fy_ptr + p, mask=m, other=0.0)
    wz1 = tl.load(fz_ptr + p, mask=m, other=0.0)
    wx0 = 1.0 - wx1
    wy0 = 1.0 - wy1
    wz0 = 1.0 - wz1
    qp = tl.load(q_ptr + p, mask=m, other=0.0)

    # row base offsets (int32)
    b00 = nx * (iy + ny * iz)
    b10 = nx * (jy + ny * iz)
    b01 = nx * (iy + ny * jz)
    b11 = nx * (jy + ny * jz)

    qx0 = qp * wx0
    qx1 = qp * wx1
    qy0 = wy0
    qy1 = wy1

    tl.atomic_add(rho_ptr + (ix + b00), qx0 * qy0 * wz0, mask=m)
    tl.atomic_add(rho_ptr + (jx + b00), qx1 * qy0 * wz0, mask=m)
    tl.atomic_add(rho_ptr + (ix + b10), qx0 * qy1 * wz0, mask=m)
    tl.atomic_add(rho_ptr + (jx + b10), qx1 * qy1 * wz0, mask=m)
    tl.atomic_add(rho_ptr + (ix + b01), qx0 * qy0 * wz1, mask=m)
    tl.atomic_add(rho_ptr + (jx + b01), qx1 * qy0 * wz1, mask=m)
    tl.atomic_add(rho_ptr + (ix + b11), qx0 * qy1 * wz1, mask=m)
    tl.atomic_add(rho_ptr + (jx + b11), qx1 * qy1 * wz1, mask=m)


def deposit(cell, fx, fy, fz, q, rho, npart, nx, ny, nz):
    ncell = nx * ny * nz
    rho[:ncell].zero_()
    if npart > 0:
        BLOCK = 128
        grid = (triton.cdiv(npart, BLOCK),)
        _deposit_particles[grid](cell, fx, fy, fz, q, rho,
                                 npart, nx, ny, nz,
                                 BLOCK=BLOCK, num_warps=4)
