import torch
import triton
import triton.language as tl

# One launch per line of the definition.
@triton.jit
def rank_two_update(A, u1, u2, v1, v2, N: tl.int64, nj: tl.int64, BLOCK: tl.constexpr):
    i = tl.program_id(1).to(tl.int64)
    j = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inside = j < nj
    tl.store(A + i * N + j, tl.load(A + i * N + j, mask=inside, other=0) + tl.load(u1 + i) * tl.load(v1 + j, mask=inside, other=0) + tl.load(u2 + i) * tl.load(v2 + j, mask=inside, other=0), mask=inside)

@triton.jit
def transposed_product(A, x, y, z, N: tl.int64, beta: tl.float64, ni: tl.int64, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inside = i < ni
    s = tl.zeros([BLOCK], dtype=tl.float64)
    for j in range(N):
        s = s + tl.load(A + j * N + i, mask=inside, other=0) * tl.load(y + j)
    tl.store(x + i, tl.load(x + i, mask=inside, other=0) + beta * s + tl.load(z + i, mask=inside, other=0), mask=inside)

@triton.jit
def product(A, w, x, N: tl.int64, alpha: tl.float64, ni: tl.int64, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inside = i < ni
    s = tl.zeros([BLOCK], dtype=tl.float64)
    for j in range(N):
        s = s + tl.load(A + i * N + j, mask=inside, other=0) * tl.load(x + j)
    tl.store(w + i, tl.load(w + i, mask=inside, other=0) + alpha * s, mask=inside)

def kernel(alpha, beta, A, u1, v1, u2, v2, w, x, y, z):
    N = A.shape[0]
    A, u1, u2, v1, v2, w, x, y, z = (torch.as_tensor(x) for x in (A, u1, u2, v1, v2, w, x, y, z))
    rank_two_update[(triton.cdiv(N, 128), N)](A, u1, u2, v1, v2, N, N, BLOCK=128, num_stages=1)
    transposed_product[(triton.cdiv(N, 128),)](A, x, y, z, N, beta, N, BLOCK=128, num_stages=1)
    product[(triton.cdiv(N, 128),)](A, w, x, N, alpha, N, BLOCK=128, num_stages=1)
