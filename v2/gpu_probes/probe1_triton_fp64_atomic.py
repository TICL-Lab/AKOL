# Fact 1: does tl.atomic_add on float64 pointers compile and give exact results under contention?
import torch, triton, triton.language as tl

@triton.jit
def k_vec(out, N, NSLOT: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    v = tl.full((BLOCK,), 1.0 + 2.0 ** -30, tl.float64)  # needs >24 mantissa bits
    tl.atomic_add(out + (offs % NSLOT), v, mask=m)

@triton.jit
def k_scalar(out):
    tl.atomic_add(out, 1.0 + 2.0 ** -30)  # scalar float literal -> stored as fp64

N, NSLOT, BLOCK = 1 << 22, 4, 256
out = torch.zeros(NSLOT, dtype=torch.float64, device="cuda")
h = k_vec[(N // BLOCK,)](out, N, NSLOT, BLOCK)
torch.cuda.synchronize()
per = N // NSLOT
exact = per * (1.0 + 2.0 ** -30)
print("vector: per-slot adds", per, "expected", repr(exact), "got", out.tolist())
print("vector exact:", all(x == exact for x in out.tolist()))
f32 = torch.zeros(1, dtype=torch.float32)
print("(fp32 would give e.g.", float(torch.tensor(1.0 + 2.0 ** -30, dtype=torch.float32)) * per, ")")
ptx = h.asm["ptx"]
print("PTX atomic lines:", sorted({l.strip().split()[0] for l in ptx.splitlines() if "atom" in l or "red." in l}))

out1 = torch.zeros(1, dtype=torch.float64, device="cuda")
G = 1 << 16
h2 = k_scalar[(G,)](out1)
torch.cuda.synchronize()
print("scalar: expected", repr(G * (1.0 + 2.0 ** -30)), "got", repr(out1.item()), "exact:", out1.item() == G * (1.0 + 2.0 ** -30))
print("PTX atomic lines:", sorted({l.strip().split()[0] for l in h2.asm["ptx"].splitlines() if "atom" in l or "red." in l}))
# repeat 5x for run-to-run determinism of the sum (values identical so order should not matter)
res = []
for _ in range(5):
    out.zero_(); k_vec[(N // BLOCK,)](out, N, NSLOT, BLOCK); torch.cuda.synchronize(); res.append(out[0].item())
print("repeat results identical:", len(set(res)) == 1)
