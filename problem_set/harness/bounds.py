#!/usr/bin/env python3
"""The shortest possible time for each kernel on an NVIDIA H200, and so the share of it a solution reaches.

time >= max(operations / peak rate, bytes / memory bandwidth), as in Omokage (arXiv:2611.39217, Sec. 3.3).

Operation and byte counts are Omokage's Table 2 for the seven kernels it covers, with 8-byte values instead of 4.
Three are AKOL's own, and mean "every input is read once and every output written once":
  gemver        the judge also grades the updated A, so A is read and written
  azimint_hist  both input arrays are read
  spgemm_hash   A and B are read and the row pointers of C written. The size of C is not in the judge's sizes, so its
                indices are left out. That keeps the bound valid, but loose.

Two limits on what the share means:
  jacobi_2d     the bound assumes one pass over memory per sweep. Combining sweeps can beat it, so above 100% is fair.
  trisolv       the bound ignores the chain of N dependent steps and may be out of reach.

Peaks are the vendor's. Measured peaks are lower and would raise every share: put them in peaks.json to use them.
`bounds.py` prints the bounds at the largest sizes."""

import json
import math
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
PEAKS = {
    "flops": 34e12,  # H200 SXM data sheet, FP64. The NVL card has 30e12
    "int_ops": 33.5e12,  # derived: 16,896 cores x 1.98 GHz x one 32-bit operation
    "bytes_per_second": 4.8e12,  # H200 data sheet
}
if (HERE / "peaks.json").exists():
    PEAKS |= json.loads((HERE / "peaks.json").read_text())

# kernel: (operations, bytes), as functions of the sizes the judge reports
COUNTS = {
    "gemm": lambda s: (
        2 * s["NI"] * s["NJ"] * s["NK"],
        8 * (2 * s["NI"] * s["NJ"] + (s["NI"] + s["NJ"]) * s["NK"]),
    ),
    "jacobi_2d": lambda s: (10 * s["TSTEPS"] * (s["N"] - 2) ** 2, 32 * s["TSTEPS"] * s["N"] ** 2),
    "azimint_hist": lambda s: (0, 16 * s["N"]),
    "gemver": lambda s: (4 * s["N"] ** 2, 16 * s["N"] ** 2),
    "gramschmidt": lambda s: (
        s["M"] * s["N"] * (2 * s["N"] + 3),
        4 * s["N"] * (4 * s["M"] + s["N"] + 1),
    ),
    "deriche": lambda s: (32 * s["H"] * s["W"], 16 * s["H"] * s["W"]),
    "nussinov": lambda s: (s["N"] ** 3 / 3, 4 * (s["N"] ** 2 + 2 * s["N"] - 1)),
    "trisolv": lambda s: (s["N"] ** 2, 4 * s["N"] * (s["N"] + 5)),
    "spgemm_hash": lambda s: (0, 8 * (s["nnz_A"] + s["nnz_B"] + 2 * (s["M"] + 1) + s["K"] + 1)),
}


def bound(kernel, sizes):
    """(seconds, what limits it)"""
    operations, moved = COUNTS[kernel](sizes)
    compute = operations / PEAKS["int_ops" if kernel == "nussinov" else "flops"]
    memory = moved / PEAKS["bytes_per_second"]
    return max(compute, memory), "compute" if compute > memory else "memory"


def share(kernel, inputs):
    """Bound time over measured time, as a geometric mean over the timed inputs. None if a size is missing or a run was
    cut off."""
    if any(x.get("stopped") for x in inputs):
        return None
    try:
        ratios = [bound(kernel, x["sizes"])[0] / (x["ns"] * 1e-9) for x in inputs]
    except KeyError:
        return None
    return math.exp(sum(map(math.log, ratios)) / len(ratios)) if ratios else None


if __name__ == "__main__":
    print("| Kernel | Largest size | Bound (ms) | Limited by |\n|---|---|---|---|")
    for p in json.loads((HERE.parent / "problems.json").read_text())["problems"]:
        sizes = p["hpcagent_bench"]["xl_sizes"]
        time, limit = bound(p["name"], sizes)
        print(
            f"| `{p['name']}` | {', '.join(f'{k}={v}' for k, v in sizes.items())} | {time * 1e3:.3g} | {limit} |"
        )
