import torch
import triton
import triton.language as tl

_SENT = 0x7FF8000000000BAD   # NaN bit pattern used as "not ready" sentinel
_scratch = {}

_ROWS = 32
_W = 16
_LONG = 64
_LB = 256


@triton.jit(do_not_specialize=["n", "m", "k", "last"])
def _step(row_ptr, col_idx, val, b, z, xs, x, cur, nxt, n, m, k, last,
          SENT: tl.constexpr, ROWS: tl.constexpr, W: tl.constexpr,
          LONG: tl.constexpr, LB: tl.constexpr):
    pid = tl.program_id(0)
    r0 = pid * ROWS
    ar = tl.arange(0, ROWS)
    rows = r0 + ar
    rmask = rows < n
    start = tl.load(row_ptr + rows, mask=rmask, other=0)
    end = tl.load(row_ptr + rows + 1, mask=rmask, other=1)
    diag = end - 1
    ln = diag - start
    dval = tl.load(val + diag, mask=rmask, other=1.0)
    inv = 1.0 / dval

    # reset the buffer of the next step
    sent = tl.full([ROWS], SENT, tl.int64).to(tl.float64, bitcast=True)
    tl.store(nxt + rows, sent, mask=rmask)

    # right-hand side
    bi = tl.load(b + rows, mask=rmask, other=0.0)
    isch = rmask & ((rows % 4) == 0)
    j = rows // 4
    zz = tl.load(z + k * m + j, mask=isch, other=0.0)
    rhs = tl.where(isch, bi + 0.5 * zz, bi)
    if k > 0:
        pv = tl.load(xs + (k - 1) * m + (m - 1 - j), mask=isch, other=0.0)
        sg = (pv > 0.0).to(tl.float64) - (pv < 0.0).to(tl.float64)
        rhs = tl.where(isch, rhs + 0.5 * sg, rhs)

    # intra-program entries: always within the last ROWS entries before diag
    ia = tl.arange(0, ROWS)
    p2 = diag[:, None] - ROWS + ia[None, :]
    m2 = (p2 >= start[:, None]) & rmask[:, None]
    c2 = tl.load(col_idx + p2, mask=m2, other=-1)
    intra = m2 & (c2 >= r0)
    w2 = tl.load(val + p2, mask=intra, other=0.0)

    # phase 1: external entries (columns < r0), short rows in a 2D tile
    ext = tl.zeros([ROWS], dtype=tl.float64)
    isshort = ln <= LONG
    maxs = tl.max(tl.where(isshort, ln, 0), axis=0)
    wa = tl.arange(0, W)
    for t0 in range(0, maxs, W):
        p = start[:, None] + t0 + wa[None, :]
        mk = (p < diag[:, None]) & isshort[:, None]
        c = tl.load(col_idx + p, mask=mk, other=0)
        me = mk & (c < r0)
        w = tl.load(val + p, mask=me, other=0.0)
        v = tl.load(cur + c, mask=me, other=0.0, volatile=True)
        nr = me & (v.to(tl.int64, bitcast=True) == SENT)
        while tl.max(tl.max(nr.to(tl.int32), axis=1), axis=0) > 0:
            v = tl.load(cur + c, mask=me, other=0.0, volatile=True)
            nr = me & (v.to(tl.int64, bitcast=True) == SENT)
        ext += tl.sum(w * v, axis=1)

    # long rows: one at a time with a 1D tile
    nlong = tl.sum((rmask & (ln > LONG)).to(tl.int32), axis=0)
    if nlong > 0:
        lb = tl.arange(0, LB)
        for r in range(0, ROWS):
            lnr = tl.sum(tl.where(ar == r, ln, 0), axis=0)
            if lnr > LONG:
                s0 = tl.sum(tl.where(ar == r, start, 0), axis=0)
                dg = s0 + lnr
                acc = tl.zeros([LB], dtype=tl.float64)
                for q0 in range(s0, dg, LB):
                    q = q0 + lb
                    mq = q < dg
                    cq = tl.load(col_idx + q, mask=mq, other=0)
                    meq = mq & (cq < r0)
                    wq = tl.load(val + q, mask=meq, other=0.0)
                    vq = tl.load(cur + cq, mask=meq, other=0.0, volatile=True)
                    nrq = meq & (vq.to(tl.int64, bitcast=True) == SENT)
                    while tl.max(nrq.to(tl.int32), axis=0) > 0:
                        vq = tl.load(cur + cq, mask=meq, other=0.0, volatile=True)
                        nrq = meq & (vq.to(tl.int64, bitcast=True) == SENT)
                    acc += wq * vq
                ext = tl.where(ar == r, ext + tl.sum(acc, axis=0), ext)

    # phase 2: resolve intra-program dependencies in rounds
    pend = rmask.to(tl.int32)
    while tl.max(pend, axis=0) > 0:
        pm = intra & (pend[:, None] != 0)
        v2 = tl.load(cur + c2, mask=pm, other=0.0, volatile=True)
        nr2 = pm & (v2.to(tl.int64, bitcast=True) == SENT)
        blk = tl.max(nr2.to(tl.int32), axis=1)
        rdy = (pend != 0) & (blk == 0)
        s2 = tl.sum(tl.where(pm & (blk[:, None] == 0), w2 * v2, 0.0), axis=1)
        xv = (rhs - (ext + s2)) * inv
        tl.store(cur + rows, xv, mask=rdy)
        tl.store(xs + k * m + j, xv, mask=rdy & isch)
        tl.store(x + rows, xv, mask=rdy & (last != 0))
        pend = tl.where(rdy, 0, pend)
        tl.debug_barrier()


def sptrsv(row_ptr, col_idx, val, b, z, n, R, x, xs):
    dev = x.device
    ent = _scratch.get(dev)
    need = max(n, 1)
    if ent is None or ent[0].numel() < need:
        cap = ((need + 15) // 16) * 16
        ent = (torch.empty(cap, dtype=torch.float64, device=dev),
               torch.empty(cap, dtype=torch.float64, device=dev))
        _scratch[dev] = ent
    bufA, bufB = ent
    bufA.view(torch.int64)[:n].fill_(_SENT)
    m = (n + 3) // 4
    grid = (triton.cdiv(n, _ROWS),)
    for k in range(R):
        cur = bufA if (k % 2 == 0) else bufB
        nxt = bufB if (k % 2 == 0) else bufA
        last = 1 if k == R - 1 else 0
        _step[grid](row_ptr, col_idx, val, b, z, xs, x, cur, nxt, n, m, k, last,
                    SENT=_SENT, ROWS=_ROWS, W=_W, LONG=_LONG, LB=_LB,
                    num_warps=4)
