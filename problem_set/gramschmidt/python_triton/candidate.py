import torch
import triton
import triton.language as tl

# Four launches per column.
@triton.jit
def column_norm(A, R, k: tl.int64, M: tl.int64, N: tl.int64):
    s = tl.zeros((), dtype=tl.float64)
    for i in range(M):
        a = tl.load(A + i * N + k)
        s = s + a * a
    tl.store(R + k * N + k, tl.sqrt(s))

@triton.jit
def scale_column(A, Q, R, k: tl.int64, N: tl.int64, ni: tl.int64, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inside = i < ni
    tl.store(Q + i * N + k, tl.load(A + i * N + k, mask=inside, other=0) / tl.load(R + k * N + k), mask=inside)

@triton.jit
def project(A, Q, R, k: tl.int64, M: tl.int64, N: tl.int64, nc: tl.int64, BLOCK: tl.constexpr):
    c = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inside = c < nc
    j = k + 1 + c
    s = tl.zeros([BLOCK], dtype=tl.float64)
    for i in range(M):
        s = s + tl.load(Q + i * N + k) * tl.load(A + i * N + j, mask=inside, other=0)
    tl.store(R + k * N + j, s, mask=inside)

@triton.jit
def subtract(A, Q, R, k: tl.int64, N: tl.int64, nc: tl.int64, BLOCK: tl.constexpr):
    i = tl.program_id(1).to(tl.int64)
    c = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inside = c < nc
    j = k + 1 + c
    tl.store(A + i * N + j, tl.load(A + i * N + j, mask=inside, other=0) - tl.load(Q + i * N + k) * tl.load(R + k * N + j, mask=inside, other=0), mask=inside)

def kernel(A, Q, R, N):
    M = A.shape[0]
    A, Q, R = (torch.as_tensor(x) for x in (A, Q, R))
    for k in range(N):
        column_norm[(1,)](A, R, k, M, N, num_warps=1, num_stages=1)
        scale_column[(triton.cdiv(M, 128),)](A, Q, R, k, N, M, BLOCK=128, num_stages=1)
        if k + 1 < N:
            project[(triton.cdiv(N - k - 1, 128),)](A, Q, R, k, M, N, N - k - 1, BLOCK=128, num_stages=1)
            subtract[(triton.cdiv(N - k - 1, 128), M)](A, Q, R, k, N, N - k - 1, BLOCK=128, num_stages=1)
