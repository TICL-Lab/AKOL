# Fact 6 (Triton): kernels to run under compute-sanitizer.
#   clean : masked copy + a tl.dot (uses shared memory) -> expect 0 errors
#   oob   : store far beyond the allocation (mask dropped) -> memcheck should report invalid __global__ write
import sys, torch, triton, triton.language as tl

@triton.jit
def copy_k(x, y, n, OFF, BLOCK: tl.constexpr, MASK: tl.constexpr):
    o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if MASK:
        tl.store(y + o, tl.load(x + o, mask=o < n), mask=o < n)
    else:
        tl.store(y + o + OFF, tl.load(x + o, mask=o < n))

@triton.jit
def dot_k(a, b, c, M: tl.constexpr):
    r = tl.arange(0, M)
    x = tl.load(a + r[:, None] * M + r[None, :])
    y = tl.load(b + r[:, None] * M + r[None, :])
    tl.store(c + r[:, None] * M + r[None, :], tl.dot(x, y))

mode = sys.argv[1] if len(sys.argv) > 1 else "clean"
n = 1000
x = torch.ones(n, device="cuda"); y = torch.zeros(n, device="cuda")
if mode == "clean":
    copy_k[(triton.cdiv(n, 256),)](x, y, n, 0, 256, True)
    a = torch.randn(64, 64, device="cuda", dtype=torch.float16)
    c = torch.empty(64, 64, device="cuda", dtype=torch.float32)
    dot_k[(1,)](a, a, c, 64)
else:
    copy_k[(1,)](x, y, n, 1 << 26, 256, False)  # 256 MB past the start: outside any allocation
torch.cuda.synchronize()
print("triton", mode, "done; y.sum =", y.sum().item())
