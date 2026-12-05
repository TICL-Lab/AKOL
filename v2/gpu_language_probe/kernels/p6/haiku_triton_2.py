# Cloud-in-cell deposition: sort particles by base cell, segmented scan inside
# each block (per base cell, the 8 corner weights are summed), and one set of
# 8 float64 atomic adds per (block, cell) segment instead of per particle.
import torch
import triton
import triton.language as tl


@triton.jit
def _zero_mesh(rho_ptr, ncell, BLOCK: tl.constexpr):
    c = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(rho_ptr + c, tl.zeros((BLOCK,), dtype=tl.float64), mask=c < ncell)


@triton.jit
def _segcomb(k1, a0, a1, a2, a3, a4, a5, a6, a7,
             k2, b0, b1, b2, b3, b4, b5, b6, b7):
    same = k1 == k2
    return (k2,
            tl.where(same, a0 + b0, b0),
            tl.where(same, a1 + b1, b1),
            tl.where(same, a2 + b2, b2),
            tl.where(same, a3 + b3, b3),
            tl.where(same, a4 + b4, b4),
            tl.where(same, a5 + b5, b5),
            tl.where(same, a6 + b6, b6),
            tl.where(same, a7 + b7, b7))


@triton.jit
def _deposit_sorted(keys_ptr, perm_ptr, fx_ptr, fy_ptr, fz_ptr, q_ptr, rho_ptr,
                    npart, nx, ny, nz, BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = p < npart
    k = tl.load(keys_ptr + p, mask=m, other=-1)
    kn = tl.load(keys_ptr + p + 1, mask=(p + 1) < npart, other=-1)
    idx = tl.load(perm_ptr + p, mask=m, other=0)
    wx1 = tl.load(fx_ptr + idx, mask=m, other=0.0)
    wy1 = tl.load(fy_ptr + idx, mask=m, other=0.0)
    wz1 = tl.load(fz_ptr + idx, mask=m, other=0.0)
    qp = tl.load(q_ptr + idx, mask=m, other=0.0)
    wx0 = 1.0 - wx1
    wy0 = 1.0 - wy1
    wz0 = 1.0 - wz1
    v0 = qp * wx0 * wy0 * wz0
    v1 = qp * wx1 * wy0 * wz0
    v2 = qp * wx0 * wy1 * wz0
    v3 = qp * wx1 * wy1 * wz0
    v4 = qp * wx0 * wy0 * wz1
    v5 = qp * wx1 * wy0 * wz1
    v6 = qp * wx0 * wy1 * wz1
    v7 = qp * wx1 * wy1 * wz1

    s = tl.associative_scan((k, v0, v1, v2, v3, v4, v5, v6, v7), 0, _segcomb)
    s0 = s[1]
    s1 = s[2]
    s2 = s[3]
    s3 = s[4]
    s4 = s[5]
    s5 = s[6]
    s6 = s[7]
    s7 = s[8]

    end = m & (k != kn)
    kc = tl.where(m, k, 0)
    ix = kc % nx
    r = kc // nx
    iy = r % ny
    iz = r // ny
    jx = (ix + 1) % nx
    jy = (iy + 1) % ny
    jz = (iz + 1) % nz

    tl.atomic_add(rho_ptr + (ix + nx * (iy + ny * iz)), s0, mask=end)
    tl.atomic_add(rho_ptr + (jx + nx * (iy + ny * iz)), s1, mask=end)
    tl.atomic_add(rho_ptr + (ix + nx * (jy + ny * iz)), s2, mask=end)
    tl.atomic_add(rho_ptr + (jx + nx * (jy + ny * iz)), s3, mask=end)
    tl.atomic_add(rho_ptr + (ix + nx * (iy + ny * jz)), s4, mask=end)
    tl.atomic_add(rho_ptr + (jx + nx * (iy + ny * jz)), s5, mask=end)
    tl.atomic_add(rho_ptr + (ix + nx * (jy + ny * jz)), s6, mask=end)
    tl.atomic_add(rho_ptr + (jx + nx * (jy + ny * jz)), s7, mask=end)


def deposit(cell, fx, fy, fz, q, rho, npart, nx, ny, nz):
    BLOCK = 256
    ncell = nx * ny * nz
    _zero_mesh[(triton.cdiv(ncell, 1024),)](rho, ncell, BLOCK=1024)
    if npart > 0:
        keys, perm = torch.sort(cell)
        _deposit_sorted[(triton.cdiv(npart, BLOCK),)](
            keys, perm, fx, fy, fz, q, rho, npart, nx, ny, nz, BLOCK=BLOCK)
