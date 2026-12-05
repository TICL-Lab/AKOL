# Chunk-claiming sync-free SpTRSV: one launch per step, persistent programs
# that claim chunks of consecutive rows through an atomic counter (in row
# order), and wait on per-row flags (tag = step + 1) before reading x.
import torch
import triton
import triton.language as tl

_scratch = {}   # flags / counters kept between calls (allowed): device -> dict
_CH = 8         # rows claimed per chunk
_BLOCK = 32     # off-diagonal entries per inner block
_MAXG = 1280    # max persistent programs


@triton.jit
def _sptrsv_step(row_ptr, col_idx, val, b, z, x, xs, flags, counter, n, m, k,
                 CH: tl.constexpr, BLOCK: tl.constexpr):
    tag = k + 1
    base = tl.atomic_add(counter + k, CH)
    while base < n:
        end = tl.minimum(base + CH, n)
        for i in range(base, end):
            start = tl.load(row_ptr + i)
            diag = tl.load(row_ptr + i + 1) - 1          # diagonal is stored last
            acc = tl.zeros((BLOCK,), dtype=tl.float64)
            for p0 in range(start, diag, BLOCK):
                p = p0 + tl.arange(0, BLOCK)
                mk = p < diag
                c = tl.load(col_idx + p, mask=mk, other=0)
                ready = tl.atomic_add(flags + c, 0, mask=mk, sem="acquire")
                bad = (ready < tag) & mk
                while tl.sum(bad.to(tl.int32), axis=0) > 0:
                    ready = tl.atomic_add(flags + c, 0, mask=mk, sem="acquire")
                    bad = (ready < tag) & mk
                xv = tl.load(x + c, mask=mk, other=0.0, cache_modifier=".cg")
                acc += tl.load(val + p, mask=mk, other=0.0) * xv
            s = tl.sum(acc, axis=0)
            rhs = tl.load(b + i)
            if i % 4 == 0:
                j = i // 4
                zz = tl.load(z + k * m + j)
                rhs = rhs + 0.5 * zz
                if k > 0:
                    pv = tl.load(xs + (k - 1) * m + (m - 1 - j), cache_modifier=".cg")
                    rhs = rhs + 0.5 * ((pv > 0.0).to(tl.float64) - (pv < 0.0).to(tl.float64))
            dv = tl.load(val + diag)
            xi = (rhs - s) / dv
            tl.store(x + i, xi)
            if i % 4 == 0:
                tl.store(xs + k * m + i // 4, xi)
            tl.debug_barrier()
            tl.atomic_xchg(flags + i, tag, sem="release")
        base = tl.atomic_add(counter + k, CH)


def sptrsv(row_ptr, col_idx, val, b, z, n, R, x, xs):
    dev = x.device
    st = _scratch.get(dev)
    if (st is None or st['flags'].numel() < max(n, 1)
            or st['counter'].numel() < max(R, 1)):
        st = {
            'flags': torch.empty(max(n, 1), dtype=torch.int32, device=dev),
            'counter': torch.empty(max(R, 1), dtype=torch.int32, device=dev),
        }
        _scratch[dev] = st
    flags = st['flags']
    counter = st['counter']
    flags.zero_()
    counter.zero_()
    m = (n + 3) // 4
    nch = triton.cdiv(n, _CH)
    G = max(1, min(nch, _MAXG))
    for k in range(R):
        _sptrsv_step[(G,)](row_ptr, col_idx, val, b, z, x, xs, flags, counter,
                           n, m, k, CH=_CH, BLOCK=_BLOCK, num_warps=1)
