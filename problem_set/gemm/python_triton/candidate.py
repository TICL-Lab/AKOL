import torch
import triton
import triton.language as tl


# One program per element of C, reading its row of A and column of B in blocks.
@triton.jit
def gemm_kernel(A, B, C, NI, NJ, NK, alpha: tl.float64, beta: tl.float64, BLOCK: tl.constexpr):
    i = tl.program_id(1).to(tl.int64)
    j = tl.program_id(0).to(tl.int64)
    s = tl.zeros([BLOCK], dtype=tl.float64)
    for k0 in range(0, NK, BLOCK):
        k = k0 + tl.arange(0, BLOCK)
        inside = k < NK
        s += tl.load(A + i * NK + k, mask=inside, other=0.0) * tl.load(B + k * NJ + j, mask=inside, other=0.0)
    c = C + i * NJ + j
    tl.store(c, beta * tl.load(c) + alpha * tl.sum(s, axis=0))


def kernel(alpha, beta, C, A, B):
    c, a, b = (torch.as_tensor(x) for x in (C, A, B))
    NI, NJ = c.shape
    gemm_kernel[(NJ, NI)](a, b, c, NI, NJ, a.shape[1], alpha, beta, BLOCK=64)
