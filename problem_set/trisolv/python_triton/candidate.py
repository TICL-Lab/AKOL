import torch
import triton
import triton.language as tl

# Solve one unknown, then remove it from every later row.
@triton.jit
def copy_vector(b, r, ni: tl.int64, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inside = i < ni
    tl.store(r + i, tl.load(b + i, mask=inside, other=0), mask=inside)

@triton.jit
def solve_row(L, r, x, j: tl.int64, N: tl.int64):
    tl.store(x + j, tl.load(r + j) / tl.load(L + j * N + j))

@triton.jit
def eliminate(L, r, x, j: tl.int64, N: tl.int64, nc: tl.int64, BLOCK: tl.constexpr):
    c = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inside = c < nc
    i = j + 1 + c
    tl.store(r + i, tl.load(r + i, mask=inside, other=0) - tl.load(L + i * N + j, mask=inside, other=0) * tl.load(x + j), mask=inside)

def kernel(L, x, b, N):
    L, b, x = (torch.as_tensor(x) for x in (L, b, x))
    r = torch.empty(N, dtype=torch.float64, device="cuda")
    copy_vector[(triton.cdiv(N, 128),)](b, r, N, BLOCK=128, num_stages=1)
    for j in range(N):
        solve_row[(1,)](L, r, x, j, N, num_warps=1, num_stages=1)
        if j + 1 < N:
            eliminate[(triton.cdiv(N - j - 1, 128),)](L, r, x, j, N, N - j - 1, BLOCK=128, num_stages=1)
