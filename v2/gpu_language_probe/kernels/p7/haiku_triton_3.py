# Starter-based version (P7, Triton): R forward substitutions, one kernel launch per step.
# Sync-free: one program (one warp) per row, waits per-column on a flag, publishes its own.
# Change vs. starter: flags are never re-zeroed per call; tags keep increasing across calls.
import torch
import triton
import triton.language as tl

_scratch = {}   # device -> (flags int32 tensor, base tag counter)


@triton.jit
def _sptrsv_step(row_ptr, col_idx, val, b, z, x, xs, flags, n, m, k, tagbase, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    tag = tagbase + k + 1
    start = tl.load(row_ptr + i)
    diag = tl.load(row_ptr + i + 1) - 1          # the diagonal is stored last
    acc = tl.zeros((BLOCK,), dtype=tl.float64)
    for p0 in range(start, diag, BLOCK):
        p = p0 + tl.arange(0, BLOCK)
        mk = p < diag
        c = tl.load(col_idx + p, mask=mk, other=0)
        ready = tl.atomic_add(flags + c, 0, mask=mk, sem="acquire")
        while tl.sum(((ready != tag) & mk).to(tl.int32), axis=0) > 0:   # wait until x[c] is final
            ready = tl.atomic_add(flags + c, 0, mask=mk, sem="acquire")
        acc += tl.load(val + p, mask=mk, other=0.0) * tl.load(x + c, mask=mk, other=0.0)
    s = tl.sum(acc, axis=0)
    rhs = tl.load(b + i)
    if i % 4 == 0:
        j = i // 4
        rhs = rhs + 0.5 * tl.load(z + k * m + j)
        if k > 0:
            pv = tl.load(xs + (k - 1) * m + (m - 1 - j))           # mirrored chain row of step k-1
            rhs = rhs + 0.5 * ((pv > 0.0).to(tl.float64) - (pv < 0.0).to(tl.float64))
    xi = (rhs - s) / tl.load(val + diag)
    tl.store(x + i, xi)
    if i % 4 == 0:
        tl.store(xs + k * m + i // 4, xi)
    tl.debug_barrier()
    tl.atomic_xchg(flags + i, tag, sem="release")                   # publish: x[i] is final


def sptrsv(row_ptr, col_idx, val, b, z, n, R, x, xs):
    dev = x.device
    ent = _scratch.get(dev)
    if ent is None or ent[0].numel() < n:
        flags = torch.zeros(max(n, 1), dtype=torch.int32, device=dev)
        base = 0
    else:
        flags, base = ent
    m = (n + 3) // 4
    # tags base+1 .. base+R are unused by earlier calls (all flags are <= base)
    if base > 2_000_000_000 - R - 2:
        flags.zero_()
        base = 0
    _scratch[dev] = (flags, base + R)
    for k in range(R):
        _sptrsv_step[(n,)](row_ptr, col_idx, val, b, z, x, xs, flags, n, m, k, base,
                           BLOCK=32, num_warps=1)
