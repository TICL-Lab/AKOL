import torch
import triton
import triton.language as tl

# One launch per diagonal, j = i + d.
@triton.jit
def diagonal(seq, table, d: tl.int64, N: tl.int64, complement_sum: tl.int64, bonus: tl.int64, ni: tl.int64, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inside = i < ni
    j = i + d
    pair = tl.load(seq + i, mask=inside, other=0).to(tl.int64) + tl.load(seq + j, mask=inside, other=0).to(tl.int64)
    gain = tl.where(pair == complement_sum, bonus, 0).to(tl.int32)
    best = tl.maximum(tl.load(table + i * N + j, mask=inside, other=0), tl.load(table + i * N + j - 1, mask=inside, other=0))
    best = tl.maximum(best, tl.load(table + (i + 1) * N + j, mask=inside, other=0))
    best = tl.maximum(best, tl.load(table + (i + 1) * N + j - 1, mask=inside, other=0) + gain)
    for m in range(1, d):
        best = tl.maximum(best, tl.load(table + i * N + i + m, mask=inside, other=0) + tl.load(table + (i + m + 1) * N + j, mask=inside, other=0))
    tl.store(table + i * N + j, best, mask=inside)

def nussinov(N, seq, table, complement_sum, pair_bonus):
    seq, table = (torch.as_tensor(x) for x in (seq, table))
    if 1 < N:
        diagonal[(triton.cdiv(N - 1, 128),)](seq, table, 1, N, complement_sum, 0, N - 1, BLOCK=128, num_stages=1)
    for d in range(2, N):
        diagonal[(triton.cdiv(N - d, 128),)](seq, table, d, N, complement_sum, pair_bonus, N - d, BLOCK=128, num_stages=1)
