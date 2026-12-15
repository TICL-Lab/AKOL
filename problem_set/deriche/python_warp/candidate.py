import math

import warp as wp

wp.init()

# One thread per image line, first along j and then along i. Lines start `across` apart, pixels `along` apart.
@wp.kernel
def filter_line(src: wp.array(dtype=wp.float64), dst: wp.array(dtype=wp.float64), length: wp.int32, across: wp.int32, along: wp.int32, a1: wp.float64, a2: wp.float64, a3: wp.float64, a4: wp.float64, b1: wp.float64, b2: wp.float64):
    i = wp.tid()
    x1 = wp.float64(0.0)
    y1 = wp.float64(0.0)
    y2 = wp.float64(0.0)
    for p in range(length):
        x0 = src[i * across + p * along]
        y0 = a1 * x0 + a2 * x1 + b1 * y1 + b2 * y2
        dst[i * across + p * along] = y0
        x1 = x0
        y2 = y1
        y1 = y0
    r1 = wp.float64(0.0)
    r2 = wp.float64(0.0)
    s1 = wp.float64(0.0)
    s2 = wp.float64(0.0)
    for m in range(length):
        q = i * across + (length - 1 - m) * along
        s0 = a3 * r1 + a4 * r2 + b1 * s1 + b2 * s2
        dst[q] = dst[q] + s0
        r2 = r1
        r1 = src[q]
        s2 = s1
        s1 = s0

def kernel(alpha, imgIn, imgOut, H, W):
    imgIn = wp.array(ptr=imgIn.data.ptr, shape=imgIn.size, dtype=wp.float64, device="cuda:0")
    imgOut = wp.array(ptr=imgOut.data.ptr, shape=imgOut.size, dtype=wp.float64, device="cuda:0")
    e = math.exp(-alpha)
    k = (1.0 - e) * (1.0 - e) / (1.0 + 2.0 * alpha * e - math.exp(2.0 * alpha))
    a2 = k * e * (alpha - 1.0)
    a3 = k * e * (alpha + 1.0)
    a4 = (-k) * math.exp((-2.0) * alpha)
    b1 = 2.0 ** (-alpha)
    b2 = -math.exp((-2.0) * alpha)
    t = wp.empty(W * H, dtype=wp.float64, device="cuda:0")
    wp.launch(filter_line, dim=W, inputs=[imgIn, t, H, H, 1, k, a2, a3, a4, b1, b2], device="cuda:0")
    wp.launch(filter_line, dim=H, inputs=[t, imgOut, W, 1, H, k, a2, a3, a4, b1, b2], device="cuda:0")
