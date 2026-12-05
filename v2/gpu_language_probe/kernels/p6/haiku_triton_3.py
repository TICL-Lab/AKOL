# Cloud-in-cell deposition: sort by cell, then
#  (1) gather kernel: each mesh cell sums contributions from its 8 neighbouring
#      base cells directly (no atomics) when those base cells are sparse;
#  (2) heavy kernel: dense base cells are reduced per block of sorted particles
#      with a segmented scan, and only segment ends do float64 atomics.
import torch
import triton
import triton.language as tl

T_LIGHT = 4      # base cells with <= T_LIGHT particles use the gather path
GATHER_BLOCK = 128
HEAVY_BLOCK = 256


@triton.jit
def _acc(acc, b, m, offs_ptr, cnt_ptr, fxs_ptr, fys_ptr, fzs_ptr, qs_ptr,
         DX: tl.constexpr, DY: tl.constexpr, DZ: tl.constexpr, T: tl.constexpr):
    cnt = tl.load(cnt_ptr + b, mask=m, other=0)
    st = tl.load(offs_ptr + b, mask=m, other=0)
    ok = m & (cnt <= T)
    for j in tl.static_range(T):
        v = ok & (cnt > j)
        p = st + j
        fx = tl.load(fxs_ptr + p, mask=v, other=0.0)
        fy = tl.load(fys_ptr + p, mask=v, other=0.0)
        fz = tl.load(fzs_ptr + p, mask=v, other=0.0)
        qv = tl.load(qs_ptr + p, mask=v, other=0.0)
        wx = fx * DX + (1.0 - fx) * (1 - DX)
        wy = fy * DY + (1.0 - fy) * (1 - DY)
        wz = fz * DZ + (1.0 - fz) * (1 - DZ)
        acc = acc + qv * wx * wy * wz
    return acc


@triton.jit
def _gather(rho_ptr, offs_ptr, cnt_ptr, fxs_ptr, fys_ptr, fzs_ptr, qs_ptr,
            ncell, nx, ny, nz, T: tl.constexpr, BLOCK: tl.constexpr):
    o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = o < ncell
    ox = o % nx
    r = o // nx
    oy = r % ny
    oz = r // ny
    acc = tl.zeros((BLOCK,), dtype=tl.float64)
    for dz in tl.static_range(2):
        bz = (oz + (nz - dz)) % nz
        for dy in tl.static_range(2):
            by = (oy + (ny - dy)) % ny
            for dx in tl.static_range(2):
                bx = (ox + (nx - dx)) % nx
                b = bx + nx * (by + ny * bz)
                acc = _acc(acc, b, m, offs_ptr, cnt_ptr, fxs_ptr, fys_ptr, fzs_ptr, qs_ptr,
                           dx, dy, dz, T)
    tl.store(rho_ptr + o, acc, mask=m)


@triton.jit
def _combine(af, av, bf, bv):
    return af | bf, tl.where(bf != 0, bv, av + bv)


@triton.jit
def _heavy(rho_ptr, cs_ptr, cnt_ptr, fxs_ptr, fys_ptr, fzs_ptr, qs_ptr,
           npart, nx, ny, nz, T: tl.constexpr, B: tl.constexpr):
    lane = tl.arange(0, B)
    p = tl.program_id(0) * B + lane
    m = p < npart
    c = tl.load(cs_ptr + p, mask=m, other=-1).to(tl.int64)
    cprev = tl.load(cs_ptr + p - 1, mask=m & (p > 0), other=-1).to(tl.int64)
    cnext = tl.load(cs_ptr + p + 1, mask=(p + 1) < npart, other=-1).to(tl.int64)
    cnt = tl.load(cnt_ptr + c, mask=m, other=0)
    heavy = m & (cnt > T)
    start = (c != cprev).to(tl.int32)
    end = heavy & ((c != cnext) | (lane == B - 1))

    fx = tl.load(fxs_ptr + p, mask=heavy, other=0.0)
    fy = tl.load(fys_ptr + p, mask=heavy, other=0.0)
    fz = tl.load(fzs_ptr + p, mask=heavy, other=0.0)
    qv = tl.load(qs_ptr + p, mask=heavy, other=0.0)
    wx0 = 1.0 - fx
    wx1 = fx
    wy0 = 1.0 - fy
    wy1 = fy
    wz0 = 1.0 - fz
    wz1 = fz

    w000 = qv * wx0 * wy0 * wz0
    w100 = qv * wx1 * wy0 * wz0
    w010 = qv * wx0 * wy1 * wz0
    w110 = qv * wx1 * wy1 * wz0
    w001 = qv * wx0 * wy0 * wz1
    w101 = qv * wx1 * wy0 * wz1
    w011 = qv * wx0 * wy1 * wz1
    w111 = qv * wx1 * wy1 * wz1

    _, s000 = tl.associative_scan((start, w000), 0, _combine)
    _, s100 = tl.associative_scan((start, w100), 0, _combine)
    _, s010 = tl.associative_scan((start, w010), 0, _combine)
    _, s110 = tl.associative_scan((start, w110), 0, _combine)
    _, s001 = tl.associative_scan((start, w001), 0, _combine)
    _, s101 = tl.associative_scan((start, w101), 0, _combine)
    _, s011 = tl.associative_scan((start, w011), 0, _combine)
    _, s111 = tl.associative_scan((start, w111), 0, _combine)

    # cell coordinates of the (heavy) base cell; invalid lanes have c = -1 but are masked
    ix = c % nx
    r = c // nx
    iy = r % ny
    iz = r // ny
    jx = (ix + 1) % nx
    jy = (iy + 1) % ny
    jz = (iz + 1) % nz

    tl.atomic_add(rho_ptr + (ix + nx * (iy + ny * iz)), s000, mask=end)
    tl.atomic_add(rho_ptr + (jx + nx * (iy + ny * iz)), s100, mask=end)
    tl.atomic_add(rho_ptr + (ix + nx * (jy + ny * iz)), s010, mask=end)
    tl.atomic_add(rho_ptr + (jx + nx * (jy + ny * iz)), s110, mask=end)
    tl.atomic_add(rho_ptr + (ix + nx * (iy + ny * jz)), s001, mask=end)
    tl.atomic_add(rho_ptr + (jx + nx * (iy + ny * jz)), s101, mask=end)
    tl.atomic_add(rho_ptr + (ix + nx * (jy + ny * jz)), s011, mask=end)
    tl.atomic_add(rho_ptr + (jx + nx * (jy + ny * jz)), s111, mask=end)


def deposit(cell, fx, fy, fz, q, rho, npart, nx, ny, nz):
    ncell = nx * ny * nz
    cell = cell[:npart]
    fx = fx[:npart]
    fy = fy[:npart]
    fz = fz[:npart]
    q = q[:npart]

    # particles per base cell and their exclusive prefix offsets
    counts = torch.bincount(cell, minlength=ncell)
    offs = torch.cumsum(counts, 0) - counts

    # sort particles by base cell
    cs, perm = torch.sort(cell)
    fxs = torch.index_select(fx, 0, perm)
    fys = torch.index_select(fy, 0, perm)
    fzs = torch.index_select(fz, 0, perm)
    qs = torch.index_select(q, 0, perm)

    # every mesh cell is written here (light contributions only)
    _gather[(triton.cdiv(ncell, GATHER_BLOCK),)](
        rho, offs, counts, fxs, fys, fzs, qs, ncell, nx, ny, nz,
        T=T_LIGHT, BLOCK=GATHER_BLOCK)

    # heavy contributions are added afterwards (stream order guarantees this)
    if npart > 0:
        _heavy[(triton.cdiv(npart, HEAVY_BLOCK),)](
            rho, cs, counts, fxs, fys, fzs, qs, npart, nx, ny, nz,
            T=T_LIGHT, B=HEAVY_BLOCK)
