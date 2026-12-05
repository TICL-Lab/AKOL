# Chunked sync-free sparse triangular solve (Triton).
# Each program (one warp) processes a chunk of C consecutive rows in order.
# Row i only depends on columns < i, so a chunk only waits on earlier chunks
# (lower program ids, scheduled first) or on earlier rows of its own chunk
# (processed before it by the same program). Flags are tagged with k + 1 per step.
import torch
import triton
import triton.language as tl

_scratch = {}   # flags kept between calls (allowed): device -> int32 tensor

C_ROWS = 16


@triton.jit
def _sptrsv_chunk_step(row_ptr, col_idx, val, b, z, x, xs, flags, n, m, k,
                       C: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    tag = k + 1
    for t in range(C):
        i = pid * C + t
        if i < n:
            start = tl.load(row_ptr + i)
            diag = tl.load(row_ptr + i + 1) - 1          # the diagonal is stored last
            acc = tl.zeros((BLOCK,), dtype=tl.float64)
            for p0 in range(start, diag, BLOCK):
                p = p0 + tl.arange(0, BLOCK)
                mk = p < diag
                c = tl.load(col_idx + p, mask=mk, other=0)
                ready = tl.atomic_add(flags + c, 0, mask=mk, sem="acquire")
                while tl.sum(((ready != tag) & mk).to(tl.int32), axis=0) > 0:
                    ready = tl.atomic_add(flags + c, 0, mask=mk, sem="acquire")
                acc += tl.load(val + p, mask=mk, other=0.0) * tl.load(x + c, mask=mk, other=0.0)
            s = tl.sum(acc, axis=0)
            rhs = tl.load(b + i)
            if i % 4 == 0:
                j = i // 4
                rhs = rhs + 0.5 * tl.load(z + k * m + j)
                if k > 0:
                    pv = tl.load(xs + (k - 1) * m + (m - 1 - j))
                    rhs = rhs + 0.5 * ((pv > 0.0).to(tl.float64) - (pv < 0.0).to(tl.float64))
            xi = (rhs - s) / tl.load(val + diag)
            tl.store(x + i, xi)
            if i % 4 == 0:
                tl.store(xs + k * m + i // 4, xi)
            tl.debug_barrier()
            tl.atomic_xchg(flags + i, tag, sem="release")   # publish: x[i] is final


def sptrsv(row_ptr, col_idx, val, b, z, n, R, x, xs):
    flags = _scratch.get(x.device)
    if flags is None or flags.numel() < n:
        flags = torch.empty(max(n, 1), dtype=torch.int32, device=x.device)
        _scratch[x.device] = flags
    flags[:n].zero_()
    m = (n + 3) // 4
    grid = ((n + C_ROWS - 1) // C_ROWS,)
    for k in range(R):
        _sptrsv_chunk_step[grid](row_ptr, col_idx, val, b, z, x, xs, flags, n, m, k,
                                 C=C_ROWS, BLOCK=32, num_warps=1)
