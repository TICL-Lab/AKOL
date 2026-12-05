# Starter (P7, Triton): R forward substitutions, one kernel launch per step.
# One program (one warp, 32 lanes) per row, rows in index order
# ("sync-free"): the lanes take 32 off-diagonal entries of the row at a time,
# wait until every row they read is final for this step (a per-row flag),
# and accumulate; the program sums the lanes, writes x[i] and then sets the
# row's flag. The flags are zeroed once per call; step k marks a final row
# with the value k + 1.
# Correct and simple; this is the file to make fast.
#
# Rerun note (6 Dec): the first version (a spin loop that carried the flag
# vector and scalar `if` blocks for the chain rows) crashed Triton 3.8's
# TritonGPURemoveLayoutConversions pass on sm_75. This version keeps the
# algorithm; the spin loop carries only a scalar count, and the chain-row
# terms use masked loads/stores and tl.where instead of `if`. If it still
# fails to compile, the file falls back (once, at the first call) to
# `_sptrsv_step_scalar`: the same sync-free algorithm with one lane per row
# and a scalar spin per entry (slower on long rows); `VARIANT` records which
# one ran.
import torch
import triton
import triton.language as tl

_scratch = {}       # flags kept between calls (allowed): device -> int32 tensor
VARIANT = None      # "warp" or "scalar", set at the first call


@triton.jit(do_not_specialize=["k"])
def _sptrsv_step(row_ptr, col_idx, val, b, z, x, xs, flags, n, m, k, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    tag = k + 1
    start = tl.load(row_ptr + i)
    diag = tl.load(row_ptr + i + 1) - 1          # the diagonal is stored last
    acc = tl.zeros((BLOCK,), dtype=tl.float64)
    for p0 in range(start, diag, BLOCK):
        p = p0 + tl.arange(0, BLOCK)
        mk = p < diag
        c = tl.load(col_idx + p, mask=mk, other=0)
        waiting = 1
        while waiting > 0:                       # wait until every x[c] is final for step k
            ready = tl.atomic_add(flags + c, 0, mask=mk, sem="acquire")
            waiting = tl.sum(((ready != tag) & mk).to(tl.int32), axis=0)
        acc += tl.load(val + p, mask=mk, other=0.0) * tl.load(x + c, mask=mk, other=0.0)
    s = tl.sum(acc, axis=0)
    chain = (i % 4) == 0
    j = i // 4
    bi = tl.load(b + i)
    zj = tl.load(z + k * m + j, mask=chain, other=0.0)
    pv = tl.load(xs + (k - 1) * m + (m - 1 - j), mask=chain & (k > 0), other=0.0)   # mirrored row of step k-1
    sg = (pv > 0.0).to(tl.float64) - (pv < 0.0).to(tl.float64)
    rhs = tl.where(chain, (bi + 0.5 * zj) + 0.5 * sg, bi)
    xi = (rhs - s) / tl.load(val + diag)
    tl.store(x + i, xi)
    tl.store(xs + k * m + j, xi, mask=chain)
    tl.debug_barrier()
    tl.atomic_xchg(flags + i, tag, sem="release")                   # publish: x[i] is final


@triton.jit(do_not_specialize=["k"])
def _sptrsv_step_scalar(row_ptr, col_idx, val, b, z, x, xs, flags, n, m, k):
    i = tl.program_id(0)
    tag = k + 1
    start = tl.load(row_ptr + i)
    diag = tl.load(row_ptr + i + 1) - 1
    s = tl.load(val + diag) * 0.0               # float64 zero
    for p in range(start, diag):
        c = tl.load(col_idx + p)
        ready = tl.atomic_add(flags + c, 0, sem="acquire")
        while ready != tag:
            ready = tl.atomic_add(flags + c, 0, sem="acquire")
        s += tl.load(val + p) * tl.load(x + c)
    chain = (i % 4) == 0
    j = i // 4
    bi = tl.load(b + i)
    zj = tl.load(z + k * m + j, mask=chain, other=0.0)
    pv = tl.load(xs + (k - 1) * m + (m - 1 - j), mask=chain & (k > 0), other=0.0)
    sg = (pv > 0.0).to(tl.float64) - (pv < 0.0).to(tl.float64)
    rhs = tl.where(chain, (bi + 0.5 * zj) + 0.5 * sg, bi)
    xi = (rhs - s) / tl.load(val + diag)
    tl.store(x + i, xi)
    tl.store(xs + k * m + j, xi, mask=chain)
    tl.atomic_xchg(flags + i, tag, sem="release")


def _launch(variant, args):
    n = args[8]
    if variant == "warp":
        _sptrsv_step[(n,)](*args, BLOCK=32, num_warps=1)
    else:
        _sptrsv_step_scalar[(n,)](*args, num_warps=1)


def sptrsv(row_ptr, col_idx, val, b, z, n, R, x, xs):
    global VARIANT
    flags = _scratch.get(x.device)
    if flags is None or flags.numel() < n:
        flags = torch.empty(max(n, 1), dtype=torch.int32, device=x.device)
        _scratch[x.device] = flags
    flags.zero_()
    m = (n + 3) // 4
    for k in range(R):
        args = (row_ptr, col_idx, val, b, z, x, xs, flags, n, m, k)
        if VARIANT is None:
            try:
                _launch("warp", args)        # compiles on first use; a compile error raises here
                VARIANT = "warp"
            except Exception as e:           # compile failure: nothing was launched for this step
                print(f"[p7 triton starter] warp variant failed to compile ({type(e).__name__}); using scalar variant",
                      flush=True)
                VARIANT = "scalar"
                _launch("scalar", args)
        else:
            _launch(VARIANT, args)
