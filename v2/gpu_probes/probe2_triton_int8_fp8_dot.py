# Fact 2: Triton tl.dot with int8 x int8 -> int32, and FP8 (e4m3, e5m2) -> fp32, on this GPU.
import torch, triton, triton.language as tl, traceback

@triton.jit
def dot_k(a, b, c, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, INT: tl.constexpr):
    rm = tl.arange(0, M); rn = tl.arange(0, N); rk = tl.arange(0, K)
    x = tl.load(a + rm[:, None] * K + rk[None, :])
    y = tl.load(b + rk[:, None] * N + rn[None, :])
    if INT:
        z = tl.dot(x, y, out_dtype=tl.int32)
    else:
        z = tl.dot(x, y)
    tl.store(c + rm[:, None] * N + rn[None, :], z)

def mma_lines(ptx):
    return sorted({l.strip().split()[0] for l in ptx.splitlines() if "mma" in l or "wgmma" in l})

M = N = K = 64
print("capability", torch.cuda.get_device_capability())
# INT8
try:
    a = torch.randint(-128, 128, (M, K), dtype=torch.int8, device="cuda")
    b = torch.randint(-128, 128, (K, N), dtype=torch.int8, device="cuda")
    c = torch.empty(M, N, dtype=torch.int32, device="cuda")
    h = dot_k[(1,)](a, b, c, M, N, K, True)
    torch.cuda.synchronize()
    ref = (a.cpu().long() @ b.cpu().long()).int()
    print("INT8 dot: compiled; exact match:", torch.equal(c.cpu(), ref), "max|diff|", (c.cpu().long() - ref.long()).abs().max().item())
    print("INT8 PTX mma:", mma_lines(h.asm["ptx"]))
except Exception:
    print("INT8 dot FAILED:"); traceback.print_exc()

for name, dt in [("e4m3", getattr(torch, "float8_e4m3fn", None)), ("e5m2", getattr(torch, "float8_e5m2", None))]:
    try:
        a = (torch.randn(M, K, device="cuda") ).to(dt)
        b = (torch.randn(K, N, device="cuda") ).to(dt)
        c = torch.empty(M, N, dtype=torch.float32, device="cuda")
        h = dot_k[(1,)](a, b, c, M, N, K, False)
        torch.cuda.synchronize()
        ref = a.float().double() @ b.float().double()
        err = (c.double() - ref).abs().max().item() / ref.abs().max().item()
        print(f"FP8 {name} dot: compiled; max rel err vs fp64 ref {err:.2e}")
        print(f"FP8 {name} PTX mma:", mma_lines(h.asm["ptx"]))
    except Exception:
        print(f"FP8 {name} dot FAILED:"); traceback.print_exc()
