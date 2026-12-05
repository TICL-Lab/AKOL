"""P6 (charge deposition) for the language probe: GPU case list, case
building and the check rule. Sampler, reference and budget come from the
vendored judge oracle (oracle.py here is a verbatim copy of
akol-pub v2/harness/tasks/p6-deposit/oracle.py at commit 0670b8b).

Sizes: the five P6 regimes at P6's own timed sizes (task.yaml timed_range and
workload_range), drawn once from a fixed seed. On a T4 the atomic starter is
expected to take a few ms per call at these sizes (mesh 21-27 MB, larger than
the T4's 4 MB L2; 3.0-3.3M particles); sparse is ~0.2 ms by design (P6's
"zeroing dominates" regime). Extra correctness cases: P6's hidden small cases
(both value families) and two large exact-family cases, the last one called
twice (bit-for-bit, so a lost update or nondeterminism fails).
"""

import numpy as np

from . import oracle

NAME = "p6"
TITLE = "charge deposition (cloud-in-cell, periodic 3D mesh)"
FUNC = {"cuda": "deposit", "triton": "deposit", "julia": "deposit!", "numpy": "deposit"}
# Call order, the same in every language (the CPU track's signature).
ARGS = [("in", "cell"), ("in", "fx"), ("in", "fy"), ("in", "fz"), ("in", "q"), ("out", "rho"),
        ("scalar", "npart"), ("scalar", "nx"), ("scalar", "ny"), ("scalar", "nz")]
DTYPES = {"cell": "int32", "fx": "float64", "fy": "float64", "fz": "float64", "q": "float64", "rho": "float64"}

REGIMES = {"clouds": 1, "uniform": 0, "dense": 2, "sorted": 3}   # variant per regime (oracle.py)
TIMED_RANGE = {"n": (137, 151), "npart": (3000000, 3300000)}     # task.yaml timed_range
SPARSE_RANGE = {"n": (150, 170), "npart": (28000, 37000)}       # task.yaml workload_range.sparse
SMALL = {"n": (12, 20), "npart": (40000, 60000)}                # --small (dry runs)


def case_list(seed=6, small=False):
    rng = np.random.default_rng(seed)
    draw = lambda lo_hi: int(rng.integers(lo_hi[0], lo_hi[1] + 1))
    out = []
    big = SMALL if small else TIMED_RANGE
    for name, variant in REGIMES.items():
        out.append({"name": name, "timed": True, "sizes": {"nx": draw(big["n"]), "ny": draw(big["n"]),
                    "nz": draw(big["n"]), "npart": draw(big["npart"]), "variant": variant}})
    sp = SMALL if small else SPARSE_RANGE
    out.append({"name": "sparse", "timed": True, "sizes": {"nx": draw(sp["n"]), "ny": draw(sp["n"]),
                "nz": draw(sp["n"]), "npart": draw(sp["npart"]) // (8 if small else 1), "variant": 0}})
    for i in range(6):   # task.yaml sizes.hidden, variants 0..7 (both families)
        out.append({"name": f"hidden{i}", "timed": False, "sizes": {"nx": draw((2, 29)), "ny": draw((2, 29)),
                    "nz": draw((2, 29)), "npart": draw((1, 4000)), "variant": i if i < 4 else 4 + draw((0, 3))}})
    for i in range(2):   # task.yaml sizes.hidden_large: exact family; the last is called twice
        out.append({"name": f"large{i}", "timed": False, "repeat": i == 1,
                    "sizes": {"nx": draw((33, 61)), "ny": draw((33, 61)), "nz": draw((33, 61)),
                              "npart": draw((100001, 300001)) // (10 if small else 1), "variant": draw((4, 7))}})
    return out


def build(case, seed):
    """Inputs, scalars, output lengths and the data the check needs."""
    rng = np.random.default_rng(seed)
    inputs, params, _ = oracle.sample(rng, case["sizes"])
    nx, ny, nz = params["nx"], params["ny"], params["nz"]
    ref = oracle.reference(inputs, params)["rho"].ravel()
    budget = oracle.cell_budget(inputs, params)[0].ravel()
    scalars = {"npart": int(inputs["cell"].size), "nx": nx, "ny": ny, "nz": nz}
    outputs = {"rho": nx * ny * nz}
    checkdata = {"ref": ref, "budget": budget, "exact": oracle.is_exact_family(inputs)}
    return inputs, scalars, outputs, checkdata


def check(checkdata, got):
    """oracle.check's rule, on stored reference and budget (same lines as
    oracle.check; tests/selftest.py compares the two)."""
    ref, budget = checkdata["ref"], checkdata["budget"]
    g = np.asarray(got["rho"], dtype=np.float64).reshape(ref.shape)
    if not np.all(np.isfinite(g)):
        return False, {"worst_ratio": float("inf"), "differing_cells": int(g.size), "exact_family": checkdata["exact"]}
    ratio = float(np.max(np.abs(g - ref) / budget))
    differing = int(np.count_nonzero(g != ref))
    passed = differing == 0 if checkdata["exact"] else ratio <= 1.0
    return passed, {"worst_ratio": ratio, "differing_cells": differing, "exact_family": checkdata["exact"]}
