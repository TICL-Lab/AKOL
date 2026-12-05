# Sync-free forward substitution for all R steps in a single kernel.
# Program id p = k*n + i handles row i of step k. Ids are ordered step-major,
# and every dependency of a program has a smaller id, so in-order dispatch
# cannot deadlock.
# Flags are monotonic per row: flag[i] = number of finished steps of row i.
#  - (k,i) first waits until flag[i] >= k (its own previous step is done),
#  - for each column c it reads at step k it waits until flag[c] >= k+1,
#  - for a chain row it waits until flag[4(m-1-j)] >= k before reading step k-1.
# Per-step solutions go to a scratch buffer of size R*n (so readers of step k
# are never overwritten), chain rows also go to xs, and the last step goes to x.
import torch
import triton
import triton.language as tl

_scratch = {}   # device -> (flags int32 tensor, scratch float64 tensor), kept between calls


@triton.jit
def _sptrsv_all(row_ptr, col_idx, val, b, z, x, scr, xs, flags, n, m, R, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    k = pid // n
    i = pid - k * n

    # own previous step must be finished (keeps flag[i] monotonic)
    if k > 0:
        f = tl.atomic_add(flags + i, 0, sem="acquire")
        while f < k:
            f = tl.atomic_add(flags + i, 0, sem="acquire")

    start = tl.load(row_ptr + i)
    diag = tl.load(row_ptr + i + 1) - 1
    acc = tl.zeros((BLOCK,), dtype=tl.float64)
    for p0 in range(start, diag, BLOCK):
        p = p0 + tl.arange(0, BLOCK)
        mk = p < diag
        c = tl.load(col_idx + p, mask=mk, other=0)
        ready = tl.atomic_add(flags + c, 0, mask=mk, sem="acquire")
        while tl.sum(((ready < k + 1) & mk).to(tl.int32), axis=0) > 0:
            ready = tl.atomic_add(flags + c, 0, mask=mk, sem="acquire")
        acc += tl.load(val + p, mask=mk, other=0.0) * tl.load(scr + k * n + c, mask=mk, other=0.0)
    s = tl.sum(acc, axis=0)

    rhs = tl.load(b + i)
    if i % 4 == 0:
        j = i // 4
        rhs = rhs + 0.5 * tl.load(z + k * m + j)
        if k > 0:
            cp = 4 * (m - 1 - j)
            g = tl.atomic_add(flags + cp, 0, sem="acquire")
            while g < k:
                g = tl.atomic_add(flags + cp, 0, sem="acquire")
            pv = tl.load(scr + (k - 1) * n + cp)
            rhs = rhs + 0.5 * ((pv > 0.0).to(tl.float64) - (pv < 0.0).to(tl.float64))

    xi = (rhs - s) / tl.load(val + diag)
    tl.store(scr + k * n + i, xi)
    if i % 4 == 0:
        tl.store(xs + k * m + i // 4, xi)
    if k == R - 1:
        tl.store(x + i, xi)
    tl.debug_barrier()
    tl.atomic_xchg(flags + i, k + 1, sem="release")


def sptrsv(row_ptr, col_idx, val, b, z, n, R, x, xs):
    dev = x.device
    ent = _scratch.get(dev)
    need = R * n
    if ent is None or ent[0].numel() < n or ent[1].numel() < need:
        flags_full = torch.empty(max(n, 1), dtype=torch.int32, device=dev)
        scr_full = torch.empty(max(need, 1), dtype=torch.float64, device=dev)
        _scratch[dev] = (flags_full, scr_full)
    else:
        flags_full, scr_full = ent
    flags = flags_full[:n]
    flags.zero_()
    scr = scr_full[:need]
    m = (n + 3) // 4
    _sptrsv_all[(n * R,)](row_ptr, col_idx, val, b, z, x, scr, xs, flags, n, m, R,
                          BLOCK=32, num_warps=1)
