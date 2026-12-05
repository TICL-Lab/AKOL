"""P7 (chained sparse lower-triangular solves) for the language probe: GPU
case list, case building and the check rule. Sampler, reference and check
come from the vendored judge oracle (oracle.py here is a verbatim copy of
akol-pub v2/harness/tasks/p7-sptrsv/oracle.py at commit 0670b8b).

Sizes. P7's five regimes, rescaled for a T4 after the first run (5 Dec,
job langprobe-gpu-12051439), where the CUDA C++ starter took 20 / 109 / 283 /
20 / 2.3 ms per call (wide, hubs, mesh, chain, wide_r1) at n = 136k / 33k /
67k / 5.4k / 529k. Target: every starter call <= ~10 ms. The sync-free
starter pays ~3.7 us per dependency level per step (measured on chain), so
hubs (2K+1 levels per step, K = 80..140 hubs whatever n is) cannot get
under ~25 ms at R = 32, and mesh only at a few hundred rows. So hubs and
mesh now run R = 8 (like chain; still chained, mirrored coupling), with
smaller n; wide keeps R = 32 and wide_r1 R = 1 at P7's own size:
  wide    n ~ 50k,  R 32  (was 136k; throughput-bound: ~7.5 ms expected)
  hubs    n ~ 3.4k, R 8   (was 33k, R 32: 80-140 hubs per solve in sequence)
  mesh    n ~ 4.3k, R 8   (was 67k, R 32: depth ~ gx + 2 gy + 4 gz ~ 115)
  chain   n ~ 2.4k, R 8   (was 5.4k: depth ~ n/8)
  wide_r1 n ~ 529k, R 1   (unchanged; P7's own timed size)
Expected starter times (scaled from the measured ones): ~5-10 ms, wide_r1
~2.3 ms. These are estimates.
Extra correctness cases: P7's hidden small cases (all families, both
right-hand sides) and two "mixed" block-diagonal cases (chain|hubs|mesh),
smaller than the CPU track's 300k rows.
"""

import numpy as np

from . import oracle

NAME = "p7"
TITLE = "chained sparse lower-triangular solves (CSR forward substitution)"
FUNC = {"cuda": "sptrsv", "triton": "sptrsv", "julia": "sptrsv!", "numpy": "sptrsv"}
# Call order, the same in every language (the CPU track's signature).
ARGS = [("in", "row_ptr"), ("in", "col_idx"), ("in", "val"), ("in", "b"), ("in", "z"),
        ("scalar", "n"), ("scalar", "R"), ("out", "x"), ("out", "xs")]
DTYPES = {"row_ptr": "int64", "col_idx": "int32", "val": "float64", "b": "float64", "z": "float64",
          "x": "float64", "xs": "float64"}

# name: (variant, R, n range)
REGIMES = {
    "wide": (1, 32, (48000, 52000)),
    "hubs": (2, 8, (3200, 3600)),
    "mesh": (3, 8, (4000, 4600)),
    "chain": (0, 8, (2200, 2600)),
    "wide_r1": (1, 1, (500000, 550000)),
}


def case_list(seed=7, small=False):
    rng = np.random.default_rng(seed)
    draw = lambda lo_hi: int(rng.integers(lo_hi[0], lo_hi[1] + 1))
    out = []
    for name, (variant, R, nr) in REGIMES.items():
        n = draw(nr) // (16 if small else 1)
        out.append({"name": name, "timed": True, "sizes": {"nrows": max(n, 1500), "variant": variant, "R": R}})
    for i in range(8):   # task.yaml sizes.hidden: n 9..400, variants 0..7, R 1..4
        out.append({"name": f"hidden{i}", "timed": False,
                    "sizes": {"nrows": draw((9, 400)), "variant": i, "R": draw((1, 4))}})
    for i in range(2):   # task.yaml sizes.hidden_large (mixed), at a GPU-probe size
        out.append({"name": f"large{i}", "timed": False,
                    "sizes": {"nrows": draw((100001, 120001)) // (10 if small else 1), "variant": 8 + i,
                              "R": draw((2, 3))}})
    return out


def build(case, seed):
    rng = np.random.default_rng(seed)
    inputs, _, _ = oracle.sample(rng, case["sizes"])
    n = inputs["row_ptr"].size - 1
    R = inputs["z"].shape[0]
    ref = oracle.reference(inputs, {})
    flat = dict(inputs)
    flat["z"] = np.ascontiguousarray(inputs["z"].ravel())
    scalars = {"n": n, "R": R}
    outputs = {"x": n, "xs": inputs["z"].size}
    checkdata = {"inputs": inputs, "reference": ref, "R": R}
    return flat, scalars, outputs, checkdata


class _Case:
    def __init__(self, inputs, reference):
        self.inputs, self.reference = inputs, reference


def check(checkdata, got):
    """oracle.check itself (it re-solves a step with the candidate's signs
    when they differ from the reference's)."""
    x = np.asarray(got["x"], dtype=np.float64)
    xs = np.asarray(got["xs"], dtype=np.float64).reshape(checkdata["R"], -1)
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(xs))):
        return False, {"worst_ratio": float("inf"), "nonfinite": True}
    return oracle.check(_Case(checkdata["inputs"], checkdata["reference"]), {"x": x, "xs": xs})
