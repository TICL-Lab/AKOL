import torch
import triton
import triton.language as tl

# Split the points into CHUNKS pieces; each thread handles one piece, then the pieces are combined.
@triton.jit
def chunk_range(radius, ends, size: tl.int64, N: tl.int64):
    c = tl.program_id(0).to(tl.int64)
    lo = tl.load(radius)
    hi = tl.load(radius)
    first = c * size
    last = tl.where(first + size < N, first + size, N)
    for p in range(first, last):
        r = tl.load(radius + p)
        lo = tl.where(r < lo, r, lo)
        hi = tl.where(r > hi, r, hi)
    tl.store(ends + 2 * c, lo)
    tl.store(ends + 2 * c + 1, hi)

@triton.jit
def full_range(ends, limits, CHUNKS: tl.int64):
    lo = tl.load(ends)
    hi = tl.load(ends + 1)
    for c in range(1, CHUNKS):
        a = tl.load(ends + 2 * c)
        b = tl.load(ends + 2 * c + 1)
        lo = tl.where(a < lo, a, lo)
        hi = tl.where(b > hi, b, hi)
    tl.store(limits, lo)
    tl.store(limits + 1, hi)

@triton.jit
def chunk_histogram(data, radius, limits, sums, counts, size: tl.int64, N: tl.int64, npt: tl.int64):
    c = tl.program_id(0).to(tl.int64)
    lo = tl.load(limits)
    width = (tl.load(limits + 1) - lo) / npt.to(tl.float64)
    for b in range(npt):
        tl.store(sums + c * npt + b, 0.0)
        tl.store(counts + c * npt + b, 0.0)
    first = c * size
    last = tl.where(first + size < N, first + size, N)
    for p in range(first, last):
        r = tl.load(radius + p)
        guess = ((r - lo) / width).to(tl.int64)
        slot = tl.where(guess < npt - 1, guess, npt - 1)
        if r < lo + slot.to(tl.float64) * width:
            slot = slot - 1
        if slot < npt - 1:
            if r >= lo + (slot + 1).to(tl.float64) * width:
                slot = slot + 1
        q = c * npt + slot
        tl.store(sums + q, tl.load(sums + q) + tl.load(data + p))
        tl.store(counts + q, tl.load(counts + q) + 1.0)

@triton.jit
def combine(sums, counts, out, CHUNKS: tl.int64, npt: tl.int64, nb: tl.int64, BLOCK: tl.constexpr):
    b = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inside = b < nb
    s = tl.zeros([BLOCK], dtype=tl.float64)
    n = tl.zeros([BLOCK], dtype=tl.float64)
    for c in range(CHUNKS):
        s = s + tl.load(sums + c * npt + b, mask=inside, other=0)
        n = n + tl.load(counts + c * npt + b, mask=inside, other=0)
    tl.store(out + b, s / n, mask=inside)

def azimint_hist(data, radius, npt, out):
    N = data.size
    data, out, radius = (torch.as_tensor(x) for x in (data, out, radius))
    CHUNKS = 4096
    size = (N + CHUNKS - 1) // CHUNKS
    ends = torch.empty(2 * CHUNKS, dtype=torch.float64, device="cuda")
    limits = torch.empty(2, dtype=torch.float64, device="cuda")
    sums = torch.empty(CHUNKS * npt, dtype=torch.float64, device="cuda")
    counts = torch.empty(CHUNKS * npt, dtype=torch.float64, device="cuda")
    chunk_range[(CHUNKS,)](radius, ends, size, N, num_warps=1, num_stages=1)
    full_range[(1,)](ends, limits, CHUNKS, num_warps=1, num_stages=1)
    chunk_histogram[(CHUNKS,)](data, radius, limits, sums, counts, size, N, npt, num_warps=1, num_stages=1)
    combine[(triton.cdiv(npt, 128),)](sums, counts, out, CHUNKS, npt, npt, BLOCK=128, num_stages=1)
