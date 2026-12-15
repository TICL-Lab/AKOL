import torch
import triton
import triton.language as tl

# One thread per interior cell, one launch per sweep.
@triton.jit
def sweep(A, B, N: tl.int64, nj: tl.int64, BLOCK: tl.constexpr):
    i = tl.program_id(1).to(tl.int64)
    j = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inside = j < nj
    p = (i + 1) * N + j + 1
    tl.store(B + p, 0.2 * (tl.load(A + p, mask=inside, other=0) + tl.load(A + p - 1, mask=inside, other=0) + tl.load(A + p + 1, mask=inside, other=0) + tl.load(A + p + N, mask=inside, other=0) + tl.load(A + p - N, mask=inside, other=0)), mask=inside)

def kernel(TSTEPS, A, B):
    N = A.shape[0]
    A, B = (torch.as_tensor(x) for x in (A, B))
    for t in range(TSTEPS):
        sweep[(triton.cdiv(N - 2, 128), N - 2)](A, B, N, N - 2, BLOCK=128, num_stages=1)
        sweep[(triton.cdiv(N - 2, 128), N - 2)](B, A, N, N - 2, BLOCK=128, num_stages=1)
