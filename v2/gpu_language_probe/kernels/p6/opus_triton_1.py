import torch
import triton
import triton.language as tl

NB = 64  # number of z-bands used for the coarse binning pass


@triton.jit
def _decomp(c, nx, ny, nz):
    ix = c % nx
    r = c // nx
    iy = r % ny
    iz = r // ny
    jx = tl.where(ix + 1 == nx, 0, ix + 1)
    jy = tl.where(iy + 1 == ny, 0, iy + 1)
    jz = tl.where(iz + 1 == nz, 0, iz + 1)
    nxy = nx * ny
    zi = iz * nxy
    zj = jz * nxy
    yi = iy * nx
    yj = jy * nx
    return ix, jx, yi + zi, yj + zi, yi + zj, yj + zj


@triton.jit
def _hist(cell_ptr, cnt_ptr, npart, nxy, LZ,
          NBC: tl.constexpr, B: tl.constexpr, ITER: tl.constexpr):
    pid = tl.program_id(0)
    bins_r = tl.arange(0, NBC)
    acc = tl.zeros((NBC,), dtype=tl.int32)
    dvec = tl.zeros((B,), dtype=tl.int32)
    for it in tl.static_range(ITER):
        p = (pid * ITER + it) * B + tl.arange(0, B)
        m = p < npart
        c = tl.load(cell_ptr + p, mask=m, other=0)
        b = (c // nxy) // LZ
        cp = tl.load(cell_ptr + p - 1, mask=m & (p > 0), other=0)
        bp = (cp // nxy) // LZ
        dvec += ((b < bp) & m).to(tl.int32)
        oh = ((b[:, None] == bins_r[None, :]) & m[:, None]).to(tl.int32)
        acc += tl.sum(oh, 0)
    tl.atomic_add(cnt_ptr + bins_r, acc, mask=acc > 0, sem="relaxed")
    tl.atomic_add(cnt_ptr + NBC, tl.sum(dvec, 0), sem="relaxed")


@triton.jit
def _scatter(cell_ptr, fx_ptr, fy_ptr, fz_ptr, q_ptr,
             oc_ptr, ofx_ptr, ofy_ptr, ofz_ptr, oq_ptr,
             cur_ptr, npart, nxy, LZ,
             NBC: tl.constexpr, B: tl.constexpr):
    pid = tl.program_id(0)
    p = pid * B + tl.arange(0, B)
    m = p < npart
    c = tl.load(cell_ptr + p, mask=m, other=0)
    b = (c // nxy) // LZ
    bins_r = tl.arange(0, NBC)
    oh = ((b[:, None] == bins_r[None, :]) & m[:, None]).to(tl.int32)
    cnt = tl.sum(oh, 0)
    base = tl.atomic_add(cur_ptr + bins_r, cnt, mask=cnt > 0, sem="relaxed")
    base = tl.where(cnt > 0, base, 0)
    cs = tl.cumsum(oh, 0)
    rank = tl.sum(cs * oh, 1) - 1
    pb = tl.sum(oh * base[None, :], 1)
    pos = pb + rank
    fx = tl.load(fx_ptr + p, mask=m, other=0.0)
    fy = tl.load(fy_ptr + p, mask=m, other=0.0)
    fz = tl.load(fz_ptr + p, mask=m, other=0.0)
    q = tl.load(q_ptr + p, mask=m, other=0.0)
    tl.store(oc_ptr + pos, c, mask=m)
    tl.store(ofx_ptr + pos, fx, mask=m)
    tl.store(ofy_ptr + pos, fy, mask=m)
    tl.store(ofz_ptr + pos, fz, mask=m)
    tl.store(oq_ptr + pos, q, mask=m)


@triton.jit
def _deposit(cell_ptr, fx_ptr, fy_ptr, fz_ptr, q_ptr, rho_ptr, npart, nx, ny, nz,
             NG: tl.constexpr, G: tl.constexpr):
    pid = tl.program_id(0)
    p = pid * (NG * G) + tl.arange(0, NG)[:, None] * G + tl.arange(0, G)[None, :]
    m = p < npart
    c = tl.load(cell_ptr + p, mask=m, other=0)
    fx = tl.load(fx_ptr + p, mask=m, other=0.0)
    fy = tl.load(fy_ptr + p, mask=m, other=0.0)
    fz = tl.load(fz_ptr + p, mask=m, other=0.0)
    q = tl.load(q_ptr + p, mask=m, other=0.0)
    wx0 = 1.0 - fx
    wy0 = 1.0 - fy
    wz0 = 1.0 - fz
    a0 = q * wz0
    a1 = q * fz
    b00 = a0 * wy0
    b10 = a0 * fy
    b01 = a1 * wy0
    b11 = a1 * fy
    v000 = b00 * wx0
    v100 = b00 * fx
    v010 = b10 * wx0
    v110 = b10 * fx
    v001 = b01 * wx0
    v101 = b01 * fx
    v011 = b11 * wx0
    v111 = b11 * fx
    ix, jx, r00, r10, r01, r11 = _decomp(c, nx, ny, nz)

    cmin = tl.min(tl.where(m, c, 2147483647), 1)
    cmax = tl.max(tl.where(m, c, -1), 1)
    uni = cmin == cmax
    nuni = tl.sum(uni.to(tl.int32), 0)
    if nuni > 0:
        pm = m & (cmin != cmax)[:, None]
        tl.atomic_add(rho_ptr + (ix + r00), v000, mask=pm, sem="relaxed")
        tl.atomic_add(rho_ptr + (jx + r00), v100, mask=pm, sem="relaxed")
        tl.atomic_add(rho_ptr + (ix + r10), v010, mask=pm, sem="relaxed")
        tl.atomic_add(rho_ptr + (jx + r10), v110, mask=pm, sem="relaxed")
        tl.atomic_add(rho_ptr + (ix + r01), v001, mask=pm, sem="relaxed")
        tl.atomic_add(rho_ptr + (jx + r01), v101, mask=pm, sem="relaxed")
        tl.atomic_add(rho_ptr + (ix + r11), v011, mask=pm, sem="relaxed")
        tl.atomic_add(rho_ptr + (jx + r11), v111, mask=pm, sem="relaxed")
        cg = tl.where(uni, cmin, 0)
        gx, gjx, g00, g10, g01, g11 = _decomp(cg, nx, ny, nz)
        tl.atomic_add(rho_ptr + (gx + g00), tl.sum(v000, 1), mask=uni, sem="relaxed")
        tl.atomic_add(rho_ptr + (gjx + g00), tl.sum(v100, 1), mask=uni, sem="relaxed")
        tl.atomic_add(rho_ptr + (gx + g10), tl.sum(v010, 1), mask=uni, sem="relaxed")
        tl.atomic_add(rho_ptr + (gjx + g10), tl.sum(v110, 1), mask=uni, sem="relaxed")
        tl.atomic_add(rho_ptr + (gx + g01), tl.sum(v001, 1), mask=uni, sem="relaxed")
        tl.atomic_add(rho_ptr + (gjx + g01), tl.sum(v101, 1), mask=uni, sem="relaxed")
        tl.atomic_add(rho_ptr + (gx + g11), tl.sum(v011, 1), mask=uni, sem="relaxed")
        tl.atomic_add(rho_ptr + (gjx + g11), tl.sum(v111, 1), mask=uni, sem="relaxed")
    else:
        tl.atomic_add(rho_ptr + (ix + r00), v000, mask=m, sem="relaxed")
        tl.atomic_add(rho_ptr + (jx + r00), v100, mask=m, sem="relaxed")
        tl.atomic_add(rho_ptr + (ix + r10), v010, mask=m, sem="relaxed")
        tl.atomic_add(rho_ptr + (jx + r10), v110, mask=m, sem="relaxed")
        tl.atomic_add(rho_ptr + (ix + r01), v001, mask=m, sem="relaxed")
        tl.atomic_add(rho_ptr + (jx + r01), v101, mask=m, sem="relaxed")
        tl.atomic_add(rho_ptr + (ix + r11), v011, mask=m, sem="relaxed")
        tl.atomic_add(rho_ptr + (jx + r11), v111, mask=m, sem="relaxed")


_scr = {}


def _get_scratch(n, dev):
    s = _scr.get('buf')
    if s is None or s[0] < n or s[1] != dev:
        cap = max(n, 1 << 16)
        s = (cap, dev,
             torch.empty(cap, dtype=torch.int32, device=dev),
             torch.empty(cap, dtype=torch.float64, device=dev),
             torch.empty(cap, dtype=torch.float64, device=dev),
             torch.empty(cap, dtype=torch.float64, device=dev),
             torch.empty(cap, dtype=torch.float64, device=dev),
             torch.empty(NB + 1, dtype=torch.int32, device=dev))
        _scr['buf'] = s
    return s


def deposit(cell, fx, fy, fz, q, rho, npart, nx, ny, nz):
    ncell = nx * ny * nz
    rho.zero_()
    if npart <= 0:
        return
    src = (cell, fx, fy, fz, q)
    L2_BUDGET = 2_500_000
    if ncell * 8 > L2_BUDGET and npart >= (1 << 17):
        LZ = -(-nz // NB)
        nxy = nx * ny
        s = _get_scratch(npart, cell.device)
        counts = s[7]
        counts.zero_()
        HB, HIT = 256, 8
        _hist[(triton.cdiv(npart, HB * HIT),)](cell, counts, npart, nxy, LZ,
                                                NBC=NB, B=HB, ITER=HIT, num_warps=8)
        h = counts.tolist()
        desc = h[NB]
        occ = sum(1 for x in h[:NB] if x > 0)
        footprint = occ * nxy * LZ * 8 + nxy * 8
        if desc > (npart >> 8) and footprint > L2_BUDGET:
            cnt = counts[:NB]
            cursor = (torch.cumsum(cnt, 0) - cnt).to(torch.int32)
            sc, sfx, sfy, sfz, sq = s[2], s[3], s[4], s[5], s[6]
            SB = 256
            _scatter[(triton.cdiv(npart, SB),)](cell, fx, fy, fz, q,
                                                 sc, sfx, sfy, sfz, sq,
                                                 cursor, npart, nxy, LZ,
                                                 NBC=NB, B=SB, num_warps=8)
            src = (sc, sfx, sfy, sfz, sq)
    NG, G = 16, 32
    _deposit[(triton.cdiv(npart, NG * G),)](src[0], src[1], src[2], src[3], src[4], rho,
                                            npart, nx, ny, nz, NG=NG, G=G, num_warps=4)
