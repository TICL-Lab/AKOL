import torch
import triton
import triton.language as tl


@triton.jit
def _comb(k1, a1, b1, c1, d1, e1, f1, g1, h1,
          k2, a2, b2, c2, d2, e2, f2, g2, h2):
    s = k1 == k2
    return (k2,
            tl.where(s, a1 + a2, a2),
            tl.where(s, b1 + b2, b2),
            tl.where(s, c1 + c2, c2),
            tl.where(s, d1 + d2, d2),
            tl.where(s, e1 + e2, e2),
            tl.where(s, f1 + f2, f2),
            tl.where(s, g1 + g2, g2),
            tl.where(s, h1 + h2, h2))


@triton.jit
def _dep(cell_ptr, fx_ptr, fy_ptr, fz_ptr, q_ptr, out_ptr, scr_ptr,
         npart, nx, ny, nz, ncell, K,
         BLOCK: tl.constexpr, LOGB: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK
    lane = tl.arange(0, BLOCK)
    p = base + lane
    m = p < npart
    c = tl.load(cell_ptr + p, mask=m, other=0)
    key = tl.where(m, c, ncell)
    packed = (key.to(tl.int64) << LOGB) | lane.to(tl.int64)
    sp = tl.sort(packed)
    skey = (sp >> LOGB).to(tl.int32)
    sidx = (sp & (BLOCK - 1)).to(tl.int32)
    tl.store(scr_ptr + base + lane, skey)
    tl.debug_barrier()
    nxt = tl.load(scr_ptr + base + lane + 1, mask=lane < BLOCK - 1, other=-1)
    ms = skey < ncell
    last = (skey != nxt) & ms
    ndist = tl.sum(last.to(tl.int32), axis=0)
    nvalid = tl.sum(m.to(tl.int32), axis=0)

    ps = base + sidx
    wx1 = tl.load(fx_ptr + ps, mask=ms, other=0.0)
    wy1 = tl.load(fy_ptr + ps, mask=ms, other=0.0)
    wz1 = tl.load(fz_ptr + ps, mask=ms, other=0.0)
    qq = tl.load(q_ptr + ps, mask=ms, other=0.0)
    wx0 = 1.0 - wx1
    wy0 = 1.0 - wy1
    wz0 = 1.0 - wz1
    a0 = qq * wz0
    a1 = qq * wz1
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

    cc = tl.where(ms, skey, 0)
    ix = cc % nx
    r = cc // nx
    iy = r % ny
    iz = r // ny
    jx = (ix + 1) % nx
    jy = (iy + 1) % ny
    jz = (iz + 1) % nz
    o = (pid % K) * ncell
    yz00 = nx * (iy + ny * iz)
    yz10 = nx * (jy + ny * iz)
    yz01 = nx * (iy + ny * jz)
    yz11 = nx * (jy + ny * jz)
    i000 = o + ix + yz00
    i100 = o + jx + yz00
    i010 = o + ix + yz10
    i110 = o + jx + yz10
    i001 = o + ix + yz01
    i101 = o + jx + yz01
    i011 = o + ix + yz11
    i111 = o + jx + yz11

    if ndist * 2 <= nvalid:
        k, s000, s100, s010, s110, s001, s101, s011, s111 = tl.associative_scan(
            (skey, v000, v100, v010, v110, v001, v101, v011, v111), 0, _comb)
        tl.atomic_add(out_ptr + i000, s000, mask=last, sem="relaxed")
        tl.atomic_add(out_ptr + i100, s100, mask=last, sem="relaxed")
        tl.atomic_add(out_ptr + i010, s010, mask=last, sem="relaxed")
        tl.atomic_add(out_ptr + i110, s110, mask=last, sem="relaxed")
        tl.atomic_add(out_ptr + i001, s001, mask=last, sem="relaxed")
        tl.atomic_add(out_ptr + i101, s101, mask=last, sem="relaxed")
        tl.atomic_add(out_ptr + i011, s011, mask=last, sem="relaxed")
        tl.atomic_add(out_ptr + i111, s111, mask=last, sem="relaxed")
    else:
        tl.atomic_add(out_ptr + i000, v000, mask=ms, sem="relaxed")
        tl.atomic_add(out_ptr + i100, v100, mask=ms, sem="relaxed")
        tl.atomic_add(out_ptr + i010, v010, mask=ms, sem="relaxed")
        tl.atomic_add(out_ptr + i110, v110, mask=ms, sem="relaxed")
        tl.atomic_add(out_ptr + i001, v001, mask=ms, sem="relaxed")
        tl.atomic_add(out_ptr + i101, v101, mask=ms, sem="relaxed")
        tl.atomic_add(out_ptr + i011, v011, mask=ms, sem="relaxed")
        tl.atomic_add(out_ptr + i111, v111, mask=ms, sem="relaxed")


@triton.jit
def _reduce(priv_ptr, rho_ptr, ncell, K, BLOCK: tl.constexpr):
    c = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = c < ncell
    acc = tl.zeros((BLOCK,), dtype=tl.float64)
    for k in range(K):
        acc += tl.load(priv_ptr + k * ncell + c, mask=m, other=0.0)
    tl.store(rho_ptr + c, acc, mask=m)


_scr = None
_priv = None


def deposit(cell, fx, fy, fz, q, rho, npart, nx, ny, nz):
    global _scr, _priv
    ncell = nx * ny * nz
    BLOCK = 1024
    LOGB = 10
    if npart <= 0:
        rho.zero_()
        return
    grid = triton.cdiv(npart, BLOCK)
    K = 1
    if ncell <= (1 << 17):
        K = min(64, max(1, (1 << 18) // ncell))
        K = max(1, min(K, grid))
    need = grid * BLOCK + 1
    if _scr is None or _scr.numel() < need or _scr.device != cell.device:
        _scr = torch.empty(need, dtype=torch.int32, device=cell.device)
    if K == 1:
        rho.zero_()
        out = rho
    else:
        pn = K * ncell
        if _priv is None or _priv.numel() < pn or _priv.device != rho.device:
            _priv = torch.empty(max(pn, 1 << 18), dtype=torch.float64, device=rho.device)
        out = _priv
        out[:pn].zero_()
    _dep[(grid,)](cell, fx, fy, fz, q, out, _scr,
                  npart, nx, ny, nz, ncell, K,
                  BLOCK=BLOCK, LOGB=LOGB, num_warps=8)
    if K > 1:
        RB = 256
        _reduce[(triton.cdiv(ncell, RB),)](out, rho, ncell, K, BLOCK=RB)
