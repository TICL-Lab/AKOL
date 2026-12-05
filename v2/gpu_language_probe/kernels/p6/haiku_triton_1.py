# CIC charge deposition on a periodic 3D mesh (Triton).
# Mesh is zeroed with a library call; one lane per particle scatters its
# eight trilinear contributions with float64 atomic adds (relaxed ordering,
# since only the final sums matter and the tolerance allows any order).
import torch
import triton
import triton.language as tl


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

    # linear row offsets
    b00 = nx * (iy + ny * iz)
    b10 = nx * (jy + ny * iz)
    b01 = nx * (iy + ny * jz)
    b11 = nx * (jy + ny * jz)

    tl.atomic_add(rho_ptr + (ix + b00), qp * wx0 * wy0 * wz0, mask=m, sem="relaxed")
    tl.atomic_add(rho_ptr + (jx + b00), qp * wx1 * wy0 * wz0, mask=m, sem="relaxed")
    tl.atomic_add(rho_ptr + (ix + b10), qp * wx0 * wy1 * wz0, mask=m, sem="relaxed")
    tl.atomic_add(rho_ptr + (jx + b10), qp * wx1 * wy1 * wz0, mask=m, sem="relaxed")
    tl.atomic_add(rho_ptr + (ix + b01), qp * wx0 * wy0 * wz1, mask=m, sem="relaxed")
    tl.atomic_add(rho_ptr + (jx + b01), qp * wx1 * wy0 * wz1, mask=m, sem="relaxed")
    tl.atomic_add(rho_ptr + (ix + b11), qp * wx0 * wy1 * wz1, mask=m, sem="relaxed")
    tl.atomic_add(rho_ptr + (jx + b11), qp * wx1 * wy1 * wz1, mask=m, sem="relaxed")


def deposit(cell, fx, fy, fz, q, rho, npart, nx, ny, nz):
    rho.zero_()
    if npart > 0:
        BLOCK = 128
        grid = (triton.cdiv(npart, BLOCK),)
        _deposit_particles[grid](cell, fx, fy, fz, q, rho, npart, nx, ny, nz,
                                 BLOCK=BLOCK, num_warps=4)
