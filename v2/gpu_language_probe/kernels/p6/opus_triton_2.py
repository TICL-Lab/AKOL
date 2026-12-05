# Cloud-in-cell deposition on a periodic 3D mesh.
# Each program takes a tile of particles and sorts it by base cell inside the tile.
# For each of the eight corners it then sums, in order, the contributions of the
# particles that share a base cell (a segmented scan). Only the last particle of
# each run does a float64 atomic add.
# Every cell value is still a plain sum of its own additions, in some order.
# Merging runs this way cuts atomic contention for crowded or cell-ordered inputs.
import torch
import triton
import triton.language as tl


@triton.jit
def _seg_comb(k1, a0, a1, a2, a3, a4, a5, a6, a7,
              k2, b0, b1, b2, b3, b4, b5, b6, b7):
    s = k1 == k2
    return (k2,
            tl.where(s, a0 + b0, b0), tl.where(s, a1 + b1, b1),
            tl.where(s, a2 + b2, b2), tl.where(s, a3 + b3, b3),
            tl.where(s, a4 + b4, b4), tl.where(s, a5 + b5, b5),
            tl.where(s, a6 + b6, b6), tl.where(s, a7 + b7, b7))


@triton.jit
def _deposit_sorted(cell_ptr, fx_ptr, fy_ptr, fz_ptr, q_ptr, rho_ptr, npart, nx, ny, nz, ncell,
                    BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * BLOCK
    lane = tl.arange(0, BLOCK)
    p = base + lane
    m = p < npart
    c = tl.load(cell_ptr + p, mask=m, other=0)
    c = tl.where(m, c, ncell)
    key = c.to(tl.int64) * BLOCK + lane.to(tl.int64)
    skey = tl.sort(key)
    sl = (skey % BLOCK).to(tl.int32)
    sc = (skey // BLOCK).to(tl.int32)
    sm = sc < ncell
    sp = base + sl.to(tl.int64)

    wx1 = tl.load(fx_ptr + sp, mask=sm, other=0.0)
    wy1 = tl.load(fy_ptr + sp, mask=sm, other=0.0)
    wz1 = tl.load(fz_ptr + sp, mask=sm, other=0.0)
    qp = tl.load(q_ptr + sp, mask=sm, other=0.0)
    wx0 = 1.0 - wx1
    wy0 = 1.0 - wy1
    wz0 = 1.0 - wz1

    q00 = qp * wy0 * wz0
    q10 = qp * wy1 * wz0
    q01 = qp * wy0 * wz1
    q11 = qp * wy1 * wz1
    v0 = q00 * wx0
    v1 = q00 * wx1
    v2 = q10 * wx0
    v3 = q10 * wx1
    v4 = q01 * wx0
    v5 = q01 * wx1
    v6 = q11 * wx0
    v7 = q11 * wx1

    res = tl.associative_scan((sc, v0, v1, v2, v3, v4, v5, v6, v7), 0, _seg_comb)
    s0 = res[1]
    s1 = res[2]
    s2 = res[3]
    s3 = res[4]
    s4 = res[5]
    s5 = res[6]
    s6 = res[7]
    s7 = res[8]

    nidx = tl.minimum(lane + 1, BLOCK - 1)
    nxt = tl.gather(sc, nidx, 0)
    end = ((sc != nxt) | (lane == BLOCK - 1)) & sm

    cc = tl.where(sm, sc, 0)
    ix = cc % nx
    r = cc // nx
    iy = r % ny
    iz = r // ny
    jx = tl.where(ix + 1 == nx, 0, ix + 1)
    jy = tl.where(iy + 1 == ny, 0, iy + 1)
    jz = tl.where(iz + 1 == nz, 0, iz + 1)
    r00 = nx * (iy + ny * iz)
    r10 = nx * (jy + ny * iz)
    r01 = nx * (iy + ny * jz)
    r11 = nx * (jy + ny * jz)
    tl.atomic_add(rho_ptr + (ix + r00), s0, mask=end, sem="relaxed")
    tl.atomic_add(rho_ptr + (jx + r00), s1, mask=end, sem="relaxed")
    tl.atomic_add(rho_ptr + (ix + r10), s2, mask=end, sem="relaxed")
    tl.atomic_add(rho_ptr + (jx + r10), s3, mask=end, sem="relaxed")
    tl.atomic_add(rho_ptr + (ix + r01), s4, mask=end, sem="relaxed")
    tl.atomic_add(rho_ptr + (jx + r01), s5, mask=end, sem="relaxed")
    tl.atomic_add(rho_ptr + (ix + r11), s6, mask=end, sem="relaxed")
    tl.atomic_add(rho_ptr + (jx + r11), s7, mask=end, sem="relaxed")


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
    wx1 = tl.load(fx_ptr + p, mask=m, other=0.0)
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


_use_sorted = [True]


def deposit(cell, fx, fy, fz, q, rho, npart, nx, ny, nz):
    ncell = nx * ny * nz
    rho.zero_()
    if npart <= 0:
        return
    if _use_sorted[0]:
        BLOCK = 1024
        try:
            _deposit_sorted[(triton.cdiv(npart, BLOCK),)](
                cell, fx, fy, fz, q, rho, npart, nx, ny, nz, ncell,
                BLOCK=BLOCK, num_warps=8)
            return
        except Exception:
            _use_sorted[0] = False
            rho.zero_()
    BLOCK = 256
    _deposit_particles[(triton.cdiv(npart, BLOCK),)](cell, fx, fy, fz, q, rho, npart, nx, ny, nz,
                                                    BLOCK=BLOCK)
