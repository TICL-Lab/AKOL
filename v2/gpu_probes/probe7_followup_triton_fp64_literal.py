# Follow-up to p1: the scalar fp64 atomic lost the 2^-30 part. Is that the atomic, or the type of the value?
# Variants of the added value v = 1 + 2^-30 (exact only in fp64), 65536 programs each add once to one fp64 slot.
import torch, triton, triton.language as tl

V = 1.0 + 2.0 ** -30

@triton.jit
def lit(out):
    tl.atomic_add(out, 1.0 + 2.0 ** -30)                 # (a) Python float literal in the kernel

@triton.jit
def full64(out):
    tl.atomic_add(out, tl.full((), 1.0 + 2.0 ** -30, tl.float64))  # (b) literal, explicitly fp64

@triton.jit
def arg(out, v):
    tl.atomic_add(out, v)                                  # (c) Python float passed as a kernel argument

@triton.jit
def loaded(out, src):
    tl.atomic_add(out, tl.load(src))                       # (d) value loaded from an fp64 tensor

def atom_instrs(ptx):
    res = set()
    for l in ptx.splitlines():
        for tok in l.strip().rstrip(";").split():
            if tok.startswith("atom.") or tok.startswith("red."):
                res.add(tok)
    return sorted(res)

G = 1 << 16
src = torch.tensor([V], dtype=torch.float64, device="cuda")
for name, f, args in [("a literal", lit, ()), ("b tl.full fp64", full64, ()), ("c float arg", arg, (V,)), ("d loaded fp64", loaded, (src,))]:
    out = torch.zeros(1, dtype=torch.float64, device="cuda")
    try:
        h = f[(G,)](out, *args); torch.cuda.synchronize()
        sig = getattr(h, "src", None)
        print(f"({name}) exact={out.item() == G * V} got={out.item()!r} expected={G * V!r} ptx={atom_instrs(h.asm['ptx'])}")
    except Exception as e:
        print(f"({name}) FAILED: {type(e).__name__}: {str(e).strip().splitlines()[-1][:200]}")
