import math

import torch
import triton
import triton.language as tl

# One thread per image line, first along j and then along i. Lines start `across` apart, pixels `along` apart.
@triton.jit
def filter_line(src, dst, length: tl.int64, across: tl.int64, along: tl.int64, a1: tl.float64, a2: tl.float64, a3: tl.float64, a4: tl.float64, b1: tl.float64, b2: tl.float64, ni: tl.int64, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inside = i < ni
    x1 = tl.zeros([BLOCK], dtype=tl.float64)
    y1 = tl.zeros([BLOCK], dtype=tl.float64)
    y2 = tl.zeros([BLOCK], dtype=tl.float64)
    for p in range(length):
        x0 = tl.load(src + i * across + p * along, mask=inside, other=0)
        y0 = a1 * x0 + a2 * x1 + b1 * y1 + b2 * y2
        tl.store(dst + i * across + p * along, y0, mask=inside)
        x1 = x0
        y2 = y1
        y1 = y0
    r1 = tl.zeros([BLOCK], dtype=tl.float64)
    r2 = tl.zeros([BLOCK], dtype=tl.float64)
    s1 = tl.zeros([BLOCK], dtype=tl.float64)
    s2 = tl.zeros([BLOCK], dtype=tl.float64)
    for m in range(length):
        q = i * across + (length - 1 - m) * along
        s0 = a3 * r1 + a4 * r2 + b1 * s1 + b2 * s2
        tl.store(dst + q, tl.load(dst + q, mask=inside, other=0) + s0, mask=inside)
        r2 = r1
        r1 = tl.load(src + q, mask=inside, other=0)
        s2 = s1
        s1 = s0

def kernel(alpha, imgIn, imgOut, H, W):
    imgIn, imgOut = (torch.as_tensor(x) for x in (imgIn, imgOut))
    e = math.exp(-alpha)
    k = (1.0 - e) * (1.0 - e) / (1.0 + 2.0 * alpha * e - math.exp(2.0 * alpha))
    a2 = k * e * (alpha - 1.0)
    a3 = k * e * (alpha + 1.0)
    a4 = (-k) * math.exp((-2.0) * alpha)
    b1 = 2.0 ** (-alpha)
    b2 = -math.exp((-2.0) * alpha)
    t = torch.empty(W * H, dtype=torch.float64, device="cuda")
    filter_line[(triton.cdiv(W, 128),)](imgIn, t, H, H, 1, k, a2, a3, a4, b1, b2, W, BLOCK=128, num_stages=1)
    filter_line[(triton.cdiv(H, 128),)](t, imgOut, W, 1, H, k, a2, a3, a4, b1, b2, H, BLOCK=128, num_stages=1)
