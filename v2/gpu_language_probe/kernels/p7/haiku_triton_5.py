# Fused sync-free sparse triangular solve chain (Triton).
# One launch for all R steps. Program pid -> step k = pid // n, row i = pid % n
# (step-major launch order, so every dependency is launched earlier).
# flags[i] = number of completed steps of row i (monotone).
#  - (k, i) waits until flags[i] >= k          (own previous step)
#  - reads x_k[c] for off-diagonal c after flags[c] >= k + 1
#  - chain rows read x_{k-1}[4(m-1-j)] after flags[..] >= k
# Per-step values live in xbuf (R*n float64), so no step overwrites another.

import torch
import triton
import triton.language as tl

_scratch = {}


@triton.jit
def _sptrsv_all(row_ptr, col_idx, val, b, z, x, xs, xbuf, flags, n, m, R,
                BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    k = pid // n
    i = pid - k * n

    # wait until this row finished step k-1 (so publishing k+1 stays ordered)
    own = tl.atomic_add(flags + i, 0, sem="acquire")
    while own < k:
        own = tl.atomic_add(flags + i, 0, sem="acquire")

    start = tl.load(row_ptr + i)
    diag = tl.load(row_ptr + i + 1) - 1
    acc = tl.zeros((BLOCK,), dtype=tl.float64)
    base = k * n
    for p0 in range(start, diag, BLOCK):
        p = p0 + tl.arange(0, BLOCK)
        mk = p < diag
        c = tl.load(col_idx + p, mask=mk, other=0)
        ready = tl.atomic_add(flags + c, 0, mask=mk, sem="acquire")
        while tl.sum(((ready < k + 1) & mk).to(tl.int32), axis=0) > 0:
            ready = tl.atomic_add(flags + c, 0, mask=mk, sem="acquire")
        acc += tl.load(val + p, mask=mk, other=0.0) * tl.load(xbuf + base + c, mask=mk, other=0.0)
    s = tl.sum(acc, axis=0)

    rhs = tl.load(b + i)
    if i % 4 == 0:
        j = i // 4
        rhs = rhs + 0.5 * tl.load(z + k * m + j)
        if k > 0:
            cr = 4 * (m - 1 - j)
            fr = tl.atomic_add(flags + cr, 0, sem="acquire")
            while fr < k:
                fr = tl.atomic_add(flags + cr, 0, sem="acquire")
            pv = tl.load(xbuf + (k - 1) * n + cr)
            rhs = rhs + 0.5 * ((pv > 0.0).to(tl.float64) - (pv < 0.0).to(tl.float64))

    xi = (rhs - s) / tl.load(val + diag)
    tl.store(xbuf + base + i, xi)
    if k == R - 1:
        tl.store(x + i, xi)
    if i % 4 == 0:
        tl.store(xs + k * m + i // 4, xi)
    tl.debug_barrier()
    tl.atomic_xchg(flags + i, k + 1, sem="release")


def sptrsv(row_ptr, col_idx, val, b, z, n, R, x, xs):
    dev = x.device
    m = (n + 3) // 4
    st = _scratch.get(dev)
    if st is None or st["flags"].numel() < n or st["xbuf"].numel() < R * n:
        st = {
            "flags": torch.empty(max(n, 1), dtype=torch.int32, device=dev),
            "xbuf": torch.empty(max(R * n, 1), dtype=torch.float64, device=dev),
        }
        _scratch[dev] = st
    flags = st["flags"]
    xbuf = st["xbuf"]
    flags.zero_()
    _sptrsv_all[(R * n,)](row_ptr, col_idx, val, b, z, x, xs, xbuf, flags,
                          n, m, R, BLOCK=32, num_warps=1)
