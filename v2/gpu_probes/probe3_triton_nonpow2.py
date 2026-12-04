# Fact 3: must Triton tile extents (tl.arange, block shapes) be powers of two?
import torch, triton, triton.language as tl, traceback

@triton.jit
def ar(out, B: tl.constexpr):
    o = tl.arange(0, B)
    tl.store(out + o, o)

@triton.jit
def zeros_shape(out, B: tl.constexpr):
    z = tl.zeros((B,), tl.int32) + 7
    tl.store(out, tl.sum(z, axis=0))

@triton.jit
def masked(out, n, B: tl.constexpr):  # common workaround: pad to pow2 and mask
    o = tl.arange(0, B)
    tl.store(out + o, o, mask=o < n)

for B in (64, 48, 3, 100):
    out = torch.full((128,), -1, dtype=torch.int32, device="cuda")
    try:
        ar[(1,)](out, B); torch.cuda.synchronize()
        print(f"tl.arange(0,{B}): OK", out[:B].tolist() == list(range(B)))
    except Exception as e:
        print(f"tl.arange(0,{B}): FAILED -> {type(e).__name__}: {str(e).strip().splitlines()[-1][:200]}")
for B in (48,):
    out = torch.zeros(128, dtype=torch.int32, device="cuda")
    try:
        zeros_shape[(1,)](out, B); torch.cuda.synchronize(); print(f"tl.zeros(({B},)): OK")
    except Exception as e:
        print(f"tl.zeros(({B},)): FAILED -> {type(e).__name__}: {str(e).strip().splitlines()[-1][:200]}")
out = torch.full((128,), -1, dtype=torch.int32, device="cuda")
masked[(1,)](out, 48, 64); torch.cuda.synchronize()
print("workaround arange(0,64) with mask o<48: OK", out[:48].tolist() == list(range(48)), out[48].item() == -1)
