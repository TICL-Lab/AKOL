"""Judge-owned oracle for P6: cloud-in-cell charge deposition on a periodic
3D mesh with clustered particles. Sampler (four regimes, two value
families), reference, and the order-aware comparison of the card.

Never copied to a workspace, never imported by a candidate.

Regimes (sizes["variant"] % 4):
  0 uniform   base cells uniform over the mesh, random order
  1 clouds    many small clouds (about one per 4096 particles, at most 512,
              sigma 0.6..1.6 cells), 90% of the particles in clouds, random order
  2 dense     60% of the particles in 3..5 dense clouds that cover about 0.1%
              of the cells; every cloud centre sits on a face of an 8-cell tile
              (coordinates multiples of 8) and one sits on the periodic seam;
              random order. These are the hot cells.
  3 sorted    uniform base cells, particles already sorted by cell index
Families (sizes["variant"] >= 4 selects the exact one):
  general     fractions uniform in [0, 1), charges +-U(0.05, 1), 75% positive
  exact       fractions multiples of 1/8, charges small integers in
              {-3..3} \\ {0}. Every product and every partial sum of a cell is
              exact in float64 in any order, so the mesh must match the
              reference bit for bit (fixed_cells marks every cell) and one lost
              update cannot hide behind rounding.
Fixtures in every case: the last particle sits in the corner cell
(nx-1, ny-1, nz-1), so all eight of its corners wrap across periodic seams.
"""

import numpy as np

# termcheck: scaling the charges, or the fractions, must move the output.
TERMS = ["charge", "fraction"]

# Card bound (A311 / P6): |d_c| <= ATOL_FLOOR + (m_c + 16) * 2^-52 * S_c.
ATOL_FLOOR = 2.0e-14
UNIT = 2.0 ** -52
CELL_CAP = 2 ** 17  # most contributions one cell may receive (generator cap)
TILE = 8            # dense-cloud centres sit on faces of tiles of this side


def _wrap(p, n):
    p = np.mod(p, n)
    p[p >= n] = 0.0  # np.mod(-tiny, n) can round up to n
    return p


# Why: one routine places points for every regime; it returns continuous
# positions in [0, n) per axis, from which base cell and fraction are taken.
def _positions(rng, regime, npart, dims, widen=1.0):
    n = np.array(dims, dtype=np.float64)  # (nx, ny, nz)
    if regime in (0, 3):
        return rng.random((npart, 3)) * n
    ncell = float(np.prod(n))
    if regime == 1:
        nclouds = int(min(512, max(1, npart // 4096)))
        in_cloud = int(round(0.9 * npart))
        centres = rng.random((nclouds, 3)) * n
        sigmas = widen * rng.uniform(0.6, 1.6, nclouds)
    else:
        nclouds = int(rng.integers(3, 6))
        in_cloud = int(round(0.6 * npart))
        faces = np.stack([(TILE * rng.integers(0, max(1, int(d) // TILE + 1), nclouds)) % int(d) for d in dims], axis=1)
        faces[0, int(rng.integers(0, 3))] = 0  # one cloud straddles the periodic seam
        centres = faces.astype(np.float64)
        # A cube of side 4 sigma per cloud covers about 0.1% of the cells in all.
        side = (1.0e-3 * ncell / nclouds) ** (1.0 / 3.0)
        sigmas = np.full(nclouds, widen * max(0.35, side / 4.0))
    owner = rng.integers(0, nclouds, in_cloud)
    cloud = centres[owner] + sigmas[owner, None] * rng.standard_normal((in_cloud, 3))
    rest = rng.random((npart - in_cloud, 3)) * n
    return np.concatenate([cloud, rest])


def sample(rng, sizes, params=None):
    nx, ny, nz = (int(sizes[k]) for k in ("nx", "ny", "nz"))
    npart = int(sizes["npart"])
    variant = int(sizes["variant"])
    regime, exact = variant % 4, variant >= 4
    # Cell cap: a cell gets contributions from at most 8 base cells, so at
    # most 2^14 particles per base cell keeps every cell under 2^17. Clouds
    # too tight for the mesh are widened and drawn again (only at extreme
    # particle counts on small meshes; never at the judge's sizes).
    widen = 1.0
    while True:
        pos = _positions(rng, regime, npart, (nx, ny, nz), widen)
        for axis, n in enumerate((nx, ny, nz)):
            pos[:, axis] = _wrap(pos[:, axis], n)
        base_cell = np.floor(pos).astype(np.int64)
        flat = base_cell[:, 0] + nx * (base_cell[:, 1] + ny * base_cell[:, 2])
        if regime in (0, 3) or np.bincount(flat, minlength=nx * ny * nz).max() <= CELL_CAP // 8:
            break
        widen *= 1.5
    if regime != 3:
        pos = pos[rng.permutation(npart)]
    base = np.floor(pos).astype(np.int64)
    frac = pos - base  # exact, in [0, 1)
    if exact:
        frac = np.floor(frac * 8.0) / 8.0
        mag = rng.integers(1, 4, npart).astype(np.float64)
    else:
        mag = rng.uniform(0.05, 1.0, npart)
    q = np.where(rng.random(npart) < 0.75, mag, -mag)
    # Fixture: the last particle in the corner cell, all eight corners wrap.
    base[-1] = (nx - 1, ny - 1, nz - 1)
    cell = base[:, 0] + nx * (base[:, 1] + ny * base[:, 2])
    if regime == 3:
        order = np.argsort(cell, kind="stable")
        cell, frac, q = cell[order], frac[order], q[order]
    inputs = {
        "cell": cell.astype(np.int32),
        "fx": np.ascontiguousarray(frac[:, 0]),
        "fy": np.ascontiguousarray(frac[:, 1]),
        "fz": np.ascontiguousarray(frac[:, 2]),
        "q": q,
    }
    params = {"nx": nx, "ny": ny, "nz": nz}
    return inputs, params, {"ncell": nx * ny * nz}


# Why: the 8 contributions of every particle, as (cell index, value), in the
# order q * wx * wy * wz. Kernels may round the product in another order; the
# tolerance budgets that.
def contributions(inputs, params, scale=None):
    s = {term: 1.0 for term in TERMS} | (scale or {})
    nx, ny, nz = params["nx"], params["ny"], params["nz"]
    cell = inputs["cell"].astype(np.int64)
    ix, rest = cell % nx, cell // nx
    iy, iz = rest % ny, rest // ny
    q = inputs["q"] * s["charge"]
    fx, fy, fz = (inputs[k] * s["fraction"] for k in ("fx", "fy", "fz"))
    idx, val = [], []
    for dz in (0, 1):
        wz = fz if dz else 1.0 - fz
        jz = (iz + dz) % nz
        for dy in (0, 1):
            wy = fy if dy else 1.0 - fy
            jy = (iy + dy) % ny
            for dx in (0, 1):
                wx = fx if dx else 1.0 - fx
                jx = (ix + dx) % nx
                idx.append(jx + nx * (jy + ny * jz))
                val.append(q * wx * wy * wz)
    return np.concatenate(idx), np.concatenate(val)


# Why: a per-cell sum close to the exact sum of the float64 contributions.
# Each contribution is split at a per-cell scale sigma_c = 2^(e_c - 30),
# where 2^e_c > S_c: the high parts are multiples of sigma_c below 2^(e_c+1),
# so their float64 sum is exact in any order; the low parts are below
# sigma_c / 2, so their rounding error is about 2^-50 S_c at most, far below
# the card's budget. One final rounding joins the two.
def _cell_sums(idx, val, ncell):
    absum = np.bincount(idx, weights=np.abs(val), minlength=ncell)
    count = np.bincount(idx, minlength=ncell)
    exponent = np.frexp(absum)[1] + 1
    sigma = np.ldexp(1.0, exponent - 30)
    sig = sigma[idx]
    high = np.rint(val / sig) * sig
    low = val - high
    total = np.bincount(idx, weights=high, minlength=ncell) + np.bincount(idx, weights=low, minlength=ncell)
    return total, count, absum


def reference(inputs, params, scale=None):
    nx, ny, nz = params["nx"], params["ny"], params["nz"]
    idx, val = contributions(inputs, params, scale)
    total, _, _ = _cell_sums(idx, val, nx * ny * nz)
    return {"rho": total.reshape(nz, ny, nx)}


def is_exact_family(inputs):
    f = np.concatenate([inputs["fx"], inputs["fy"], inputs["fz"]]) * 8.0
    return bool(np.all(f == np.floor(f)) and np.all(inputs["q"] == np.round(inputs["q"])))


# In the exact family every cell is fixed: the mesh must match bit for bit.
def fixed_cells(inputs, params):
    if not is_exact_family(inputs):
        return {}
    return {"rho": np.ones((params["nz"], params["ny"], params["nx"]), dtype=bool)}


def cell_budget(inputs, params):
    """Per-cell allowed error of the card: 2e-14 + (m_c + 16) 2^-52 S_c."""
    nx, ny, nz = params["nx"], params["ny"], params["nz"]
    idx, val = contributions(inputs, params)
    _, count, absum = _cell_sums(idx, val, nx * ny * nz)
    return (ATOL_FLOOR + (count + 16) * UNIT * absum).reshape(nz, ny, nx), count.reshape(nz, ny, nx)


def card_check(inputs, params, reference_rho, got):
    """The card's comparison on raw arrays, for authoring and tests (the
    judge's verdict is `check` below, which applies the same rule to a case).

    Returns (passed, worst ratio |d_c| / budget_c, number of cells differing
    from the reference). Exact family: every cell bit-identical (ratio is
    reported, but any difference fails). General family: ratio <= 1."""
    got = np.asarray(got, dtype=np.float64).reshape(reference_rho.shape)
    if not np.all(np.isfinite(got)):
        return False, float("inf"), int(got.size)
    budget, _ = cell_budget(inputs, params)
    diff = np.abs(got - reference_rho)
    ratio = float(np.max(diff / budget))
    differing = int(np.count_nonzero(got != reference_rho))
    if is_exact_family(inputs):
        return differing == 0, ratio, differing
    return ratio <= 1.0, ratio, differing


def check(case, outputs):
    """The judge's correctness rule (oracle hook, akolbench.oracle_api.verdict):
    the card's per-cell rule, bit-exact on the exact family. task.yaml's
    rtol/atol then only feed the measurement-only error profiles. Same rule
    as card_check; the budget depends on the inputs only, so it is computed
    once per case and shared by the baseline's and the candidate's checks."""
    budget = getattr(case, "_p6_cell_budget", None)
    if budget is None:
        budget = cell_budget(case.inputs, case.params)[0]
        case._p6_cell_budget = budget
    reference_rho = case.reference["rho"]
    got = np.asarray(outputs["rho"], dtype=np.float64).reshape(reference_rho.shape)
    if not np.all(np.isfinite(got)):
        passed, ratio, differing = False, float("inf"), int(got.size)
    else:
        ratio = float(np.max(np.abs(got - reference_rho) / budget))
        differing = int(np.count_nonzero(got != reference_rho))
        passed = differing == 0 if is_exact_family(case.inputs) else ratio <= 1.0
    return passed, {"rule": "per cell |d_c| <= 2e-14 + (m_c+16) 2^-52 S_c; exact family bit for bit",
                    "worst_ratio": ratio, "differing_cells": differing, "exact_family": is_exact_family(case.inputs)}
