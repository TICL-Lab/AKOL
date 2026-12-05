import torch
import triton
import triton.language as tl

_BIG = 1 << 30
_scratch = None


@triton.jit
def _comb(k1, a0, a1, a2, a3, a4, a5, a6, a7,
          k2, b0, b1, b2, b3, b4, b5, b6, b7):
    # symmetric segmented-sum combine for sorted keys
    eq = k1 == k2
    gt = k1 > k2
    k = tl.maximum(k1, k2)
    r0 = tl.where(eq, a0 + b0, tl.where(gt, a0, b0))
    r1 = tl.where(eq, a1 + b1, tl.where(gt, a1, b1))
    r2 = tl.where(eq, a2 + b2, tl.where(gt, a2, b2))
    r3 = tl.where(eq, a3 + b3, tl.where(gt, a3, b3))
    r4 = tl.where(eq, a4 + b4, tl.where(gt, a4, b4))
    r5 = tl.where(eq, a5 + b5, tl.where(gt, a5, b5))
    r6 = tl.where(eq, a6 + b6, tl.where(gt, a6, b6))
    r7 = tl.where(eq, a7 + b7, tl.where(gt, a7, b7))
    return k, r0, r1, r2, r3, r4, r5, r6, r7


@triton.jit
def _dep(cell_ptr, fx_ptr, fy_ptr, fz_ptr, q_ptr, rho_ptr, scr_ptr, npart, nx, ny, nz,
         BLOCK: tl.constexpr, LOG: tl.constexpr, THRESH: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK
    ar = tl.arange(0, BLOCK)
    p = base + ar
    m = p < npart
    c = tl.load(cell_ptr + p, mask=m, other=1073741824)
    key = (c.to(tl.int64) << LOG) | ar.to(tl.int64)
    s = tl.sort(key)
    ck = (s >> LOG).to(tl.int32)
    idx = (s & (BLOCK - 1)).to(tl.int32)
    mv = ck < 1073741824
    pp = base + idx

    tl.store(scr_ptr + p, ck)
    tl.debug_barrier()
    nxt = tl.load(scr_ptr + p + 1, mask=ar < BLOCK - 1, other=-1, cache_modifier=".cg")
    is_end = nxt != ck
    me = is_end & mv
    nseg = tl.sum(me.to(tl.int32), axis=0)

    wx1 = tl.load(fx_ptr + pp, mask=mv, other=0.0)
    wy1 = tl.load(fy_ptr + pp, mask=mv, other=0.0)
    wz1 = tl.load(fz_ptr + pp, mask=mv, other=0.0)
    qv = tl.load(q_ptr + pp, mask=mv, other=0.0)
    wx0 = 1.0 - wx1
    wy0 = 1.0 - wy1
    wz0 = 1.0 - wz1
    a0 = qv * wz0
    a1 = qv * wz1
    b00 = a0 * wy0
    b01 = a0 * wy1
    b10 = a1 * wy0
    b11 = a1 * wy1
    v000 = b00 * wx0
    v100 = b00 * wx1
    v010 = b01 * wx0
    v110 = b01 * wx1
    v001 = b10 * wx0
    v101 = b10 * wx1
    v011 = b11 * wx0
    v111 = b11 * wx1

    ix = ck % nx
    r = ck // nx
    iy = r % ny
    iz = r // ny
    jx = tl.where(ix + 1 == nx, 0, ix + 1)
    jy = tl.where(iy + 1 == ny, 0, iy + 1)
    jz = tl.where(iz + 1 == nz, 0, iz + 1)
    rz0 = ny * iz
    rz1 = ny * jz
    o00 = nx * (iy + rz0)
    o10 = nx * (jy + rz0)
    o01 = nx * (iy + rz1)
    o11 = nx * (jy + rz1)

    if nseg > THRESH:
        tl.atomic_add(rho_ptr + (ix + o00), v000, mask=mv, sem="relaxed")
        tl.atomic_add(rho_ptr + (jx + o00), v100, mask=mv, sem="relaxed")
        tl.atomic_add(rho_ptr + (ix + o10), v010, mask=mv, sem="relaxed")
        tl.atomic_add(rho_ptr + (jx + o10), v110, mask=mv, sem="relaxed")
        tl.atomic_add(rho_ptr + (ix + o01), v001, mask=mv, sem="relaxed")
        tl.atomic_add(rho_ptr + (jx + o01), v101, mask=mv, sem="relaxed")
        tl.atomic_add(rho_ptr + (ix + o11), v011, mask=mv, sem="relaxed")
        tl.atomic_add(rho_ptr + (jx + o11), v111, mask=mv, sem="relaxed")
    else:
        _k, s000, s100, s010, s110, s001, s101, s011, s111 = tl.associative_scan(
            (ck, v000, v100, v010, v110, v001, v101, v011, v111), 0, _comb)
        tl.atomic_add(rho_ptr + (ix + o00), s000, mask=me, sem="relaxed")
        tl.atomic_add(rho_ptr + (jx + o00), s100, mask=me, sem="relaxed")
        tl.atomic_add(rho_ptr + (ix + o10), s010, mask=me, sem="relaxed")
        tl.atomic_add(rho_ptr + (jx + o10), s110, mask=me, sem="relaxed")
        tl.atomic_add(rho_ptr + (ix + o01), s001, mask=me, sem="relaxed")
        tl.atomic_add(rho_ptr + (jx + o01), s101, mask=me, sem="relaxed")
        tl.atomic_add(rho_ptr + (ix + o11), s011, mask=me, sem="relaxed")
        tl.atomic_add(rho_ptr + (jx + o11), s111, mask=me, sem="relaxed")


def deposit(cell, fx, fy, fz, q, rho, npart, nx, ny, nz):
    global _scratch
    rho.zero_()
    if npart <= 0:
        return
    BLOCK = 1024
    LOG = 10
    grid = triton.cdiv(npart, BLOCK)
    need = grid * BLOCK
    if _scratch is None or _scratch.numel() < need or _scratch.device != cell.device:
        _scratch = torch.empty(max(need, 1 << 20), dtype=torch.int32, device=cell.device)
    _dep[(grid,)](cell, fx, fy, fz, q, rho, _scratch, npart, nx, ny, nz,
                  BLOCK=BLOCK, LOG=LOG, THRESH=BLOCK // 2, num_warps=8)
