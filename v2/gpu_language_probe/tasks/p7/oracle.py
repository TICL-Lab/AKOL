"""Judge-owned oracle for P7: chained sparse lower-triangular solves L x_k = b_k
on controlled dependency graphs. Sampler, float64 reference, check hook, term
hook. Since review 3 one call is R solves with the same L (sizes["R"], the
first extent of z); b_k depends on the sign of x_{k-1} on the chain rows
(every STRIDE-th row), read in MIRRORED order (round 5: chain row j of step k
uses chain row m-1-j of step k-1), and on a fresh z[k] (section "the chain"
below).

Never copied to a workspace, never imported by a candidate.

The hidden regimes (sizes["variant"] % 4) are four named graph families with
controlled depth (longest dependency chain, in rows) and width (rows per
level). Since review 1 (5 Dec) the STRUCTURE IS DRAWN AFRESH ON EVERY CALL,
so no analysis (levels, schedule, ordering) can be keyed on an earlier call:

    0 chain   deep thin chains: 8 roots, then levels of 4..12 rows (random
              per level, so the depth varies around n/8); each row reads one
              random row of the level before and up to 9 more stepping back
              1..7 rows at a time (random per row)
    1 wide    shallow wide levels: 6..14 levels (random), level 0 = n/10
              roots, the other level sizes random (0.6..1.4 of the mean); each
              row reads a window of the previous level at its own relative
              position (1..15 entries, 0.1% of rows 96), plus one column of a
              random earlier level
    2 hubs    hub rows: 80..140 hubs (random), segments of random size
              (0.6..1.4 of the mean); hub s reads hub s-1 and every other row
              (random parity) of the segment before it, and is read by every
              row of the segment after it; depth 2K + 1
    3 mesh    lower part of a 27-point stencil on a gx x gy x gz grid in
              natural order, gx and gy random per call (n^(1/3) * 2^U(-0.8,
              0.8)), gz = ceil(n / (gx gy)) (the last plane may be partial):
              the pattern of an incomplete-Cholesky factor of a structured
              mesh operator; level of (x, y, z) = x + 2y + 4z

variant 8 and 9 ("mixed", hidden large cases only): one block-diagonal
matrix made of a chain block, a hubs block and a mesh block of n/3 rows each,
so every large hidden case has >= 1e5-row chain and hubs parts (races and
stale reads on weakly ordered hardware are caught there and on every timed
repetition).

variant // 4 (variant - 8 for the mixed ones) picks the right-hand side:
0 uniform in [-1, 1]; 1 impulses (a unit value at every root, the heads of
all chains, plus sparse spikes of size 1e3 and 1e-3 on a zero background),
so a read of a not-yet-final x_j gives a visibly wrong value far
downstream, and every x_i is nonzero (weights are positive).

Shapes. The harness writes every timed repetition into buffers made for the
first one, so array SHAPES must depend on (nrows, variant) only. Each family
therefore draws its structure, then removes random non-essential entries
until the off-diagonal count equals a fixed target T(n, family) (a few
percent of the entries; the last entry of each row, which sets the row's
level, is never removed, so levels, depth and roots are unchanged). If a
draw falls short of T (small n only), entries pointing to strictly earlier
levels are added, which also leaves the levels unchanged. row_ptr and
col_idx are therefore new on every call.

Values (F403 guard). Every row has a diagonal d_i in [0.5, 2] and
off-diagonals -d_i * w_ij with w_ij > 0 and sum_j w_ij = 1 (theta = 1): the
sign and size pattern of an incomplete-Cholesky factor of a near-singular
M-matrix (a diffusion operator). Then x_i = b_i/d_i + sum_j w_ij x_j, so x_i
is the expected sum of b/d along a random backward walk from row i: the
influence of a far row does not decay with distance. A Jacobi or Neumann
sweep therefore needs about as many sweeps as the depth, and solving windows
of rows independently with an overlap misses the tolerance, while honest
forward substitution stays accurate (errors grow at most linearly with the
depth; tests/test_task_p7-sptrsv.py measures both). Roots (rows with no
off-diagonal entry) appear only at level 0, so no walk is cut short in the
middle of a chain.
"""

import math
from operator import mul

import numpy as np

# The off-diagonal products l_ij * x_j (the whole coupling) and the diagonal.
TERMS = ["coupling", "diagonal"]

# The task tolerance (task.yaml), used by check().
RTOL = ATOL = 1.0e-9

FAMILIES = ("chain", "wide", "hubs", "mesh")
MIXED = (8, 9)          # block-diagonal chain | hubs | mesh (hidden large cases)
CHAIN_ROOTS = 8
CHAIN_WIDTH = (4, 12)   # rows per level, uniform, per level
CHAIN_K = (2, 10)       # entries per row (incl. the one in the previous level)
CHAIN_GAP = 6           # extra columns step back by 1..1+CHAIN_GAP rows
WIDE_LEVELS = (6, 14)
WIDE_K = (1, 15)
WIDE_LONG = (0.001, 96)  # share of rows with a long window, and its length
HUBS = (80, 140)
HUBS_K = (2, 12)
HUB_MAX_ENTRIES = 16000
SIZE_JITTER = (0.6, 1.4)
MESH_SPREAD = 0.8       # gx, gy = n^(1/3) * 2^U(-0.8, 0.8)
WINDOW = 2048           # half-width of the column window of the wide and hubs families

# Target off-diagonal count per family: c * (n - roots) - m * sqrt(n), never
# below one entry per non-root row (tests/test_task_p7-sptrsv.py checks over
# many seeds and sizes that draws almost never need the add fallback).
TARGET = {"chain": (5.6, 40.0), "wide": (8.4, 60.0), "hubs": (7.0, 60.0)}


# ---------------------------------------------------------------- helpers


# Flat entries of rows with m[r] entries each: (row of each entry, index j
# of the entry within its row, start offset of each row in the flat array).
def _flat(m):
    starts = np.zeros(m.size + 1, dtype=np.int64)
    np.cumsum(m, out=starts[1:])
    row = np.repeat(np.arange(m.size, dtype=np.int64), m)
    j = np.arange(int(starts[-1]), dtype=np.int64) - starts[row]
    return row, j, starts


# m distinct ascending columns per row from the window [lo, hi), one per
# integer stratum (m <= hi - lo). Flat output, rows in order.
def _strata(rng, lo, hi, m):
    row, j, _ = _flat(m)
    width, mm = (hi - lo)[row], m[row]
    first = (width * j) // mm
    last = (width * (j + 1)) // mm
    return row, lo[row] + first + np.floor(rng.random(row.size) * (last - first)).astype(np.int64)


# The window of rows [lo, hi) seen by a row at relative position f (0..1) of
# its own group: the same relative position in the group [a, b), +- WINDOW.
def _window(a, b, f):
    c = a + np.floor(f * (b - a)).astype(np.int64)
    lo = np.maximum(a, c - WINDOW)
    hi = np.minimum(b, c + WINDOW)
    return lo, np.maximum(hi, lo + 1)


# Random group sizes summing to `total`, each >= 1, proportional to
# U(SIZE_JITTER). Requires total >= count.
def _sizes(rng, total, count):
    w = rng.uniform(*SIZE_JITTER, count)
    s = 1 + np.floor(w / w.sum() * (total - count)).astype(np.int64)
    s[rng.integers(0, count)] += total - int(s.sum())
    return s


# ---------------------------------------------------------------- structure
# Each builder returns (rows, cols, roots): flat int64 arrays of the
# off-diagonal entries, rows in order and columns of a row strictly
# ascending and < row; `roots` = number of rows with no entry (all at level
# 0). In every family the LAST entry of a non-root row lies in the level just
# before the row's own, so it alone sets the row's level.


def _chain(rng, n):
    roots = min(n, CHAIN_ROOTS)
    widths = rng.integers(CHAIN_WIDTH[0], CHAIN_WIDTH[1] + 1, n // CHAIN_WIDTH[0] + 2)
    starts = np.concatenate([[0, roots], roots + np.cumsum(widths)])
    starts = starts[: np.searchsorted(starts, n) + 1]
    starts[-1] = n
    i = np.arange(roots, n, dtype=np.int64)
    level = np.searchsorted(starts, i, side="right") - 1
    a, b = starts[level - 1], starts[level]                     # the previous level
    spine = a + np.floor(rng.random(i.size) * (b - a)).astype(np.int64)
    k = rng.integers(CHAIN_K[0], CHAIN_K[1] + 1, i.size) - 1     # extra entries
    row, j, _ = _flat(k)
    steps = 1 + rng.integers(0, CHAIN_GAP + 1, row.size)
    back = np.cumsum(steps)
    first = np.zeros(k.size + 1, dtype=np.int64)
    np.cumsum(k, out=first[1:])
    base = np.concatenate([[0], back])[first[:-1]]              # cumsum before each row
    col = spine[row] - (back - base[row])                       # descending within a row
    valid = col >= 0                                            # a prefix of each row
    kept = np.bincount(row, weights=valid, minlength=k.size).astype(np.int64)
    m = kept + 1
    _, _, out_starts = _flat(m)
    cols = np.empty(int(out_starts[-1]), dtype=np.int64)
    cols[out_starts[1:] - 1] = spine
    sel = np.flatnonzero(valid)
    r = row[sel]
    cols[out_starts[r] + (kept[r] - 1 - j[sel])] = col[sel]     # reversed: ascending
    return np.repeat(i, m), cols, roots


def _wide(rng, n):
    levels = int(max(1, min(rng.integers(WIDE_LEVELS[0], WIDE_LEVELS[1] + 1), n // 4)))
    n0 = max(1, n // 10) if levels > 1 else n
    sizes = np.concatenate([[n0], _sizes(rng, n - n0, levels - 1)]) if levels > 1 else np.array([n])
    starts = np.concatenate([[0], np.cumsum(sizes)])
    i = np.arange(n0, n, dtype=np.int64)
    level = np.searchsorted(starts, i, side="right") - 1
    f = (i - starts[level]) / sizes[level]
    lo, hi = _window(starts[level - 1], starts[level], f)
    k = rng.integers(WIDE_K[0], WIDE_K[1] + 1, i.size)
    k = np.where(rng.random(i.size) < WIDE_LONG[0], WIDE_LONG[1], k)
    k = np.minimum(k, hi - lo)
    near_row, near = _strata(rng, lo, hi, k)
    has_far = level >= 2
    far_level = np.where(has_far, np.floor(rng.random(i.size) * np.maximum(level - 1, 1)).astype(np.int64), 0)
    flo, fhi = _window(starts[far_level], starts[far_level + 1], f)
    far = np.floor(flo + rng.random(i.size) * (fhi - flo)).astype(np.int64)
    m = k + has_far
    _, _, out = _flat(m)
    cols = np.empty(int(out[-1]), dtype=np.int64)
    cols[out[:-1][has_far]] = far[has_far]                      # far column first (smaller)
    cols[out[near_row] + has_far[near_row] + (np.arange(near_row.size) - np.repeat(np.cumsum(k) - k, k))] = near
    return np.repeat(i, m), cols, n0


# Layout: seg_0 (roots), hub_1, seg_1, hub_2, seg_2, ..., hub_K, seg_K.
# Levels: seg_0 = 0, hub_s = 2s - 1, seg_s = 2s.
def _hubs(rng, n):
    K = int(max(0, min(rng.integers(HUBS[0], HUBS[1] + 1), (n - 1) // 8)))
    if K == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), n
    seg = _sizes(rng, n - K, K + 1)
    seg_lo = np.zeros(K + 1, dtype=np.int64)
    seg_lo[1:] = np.cumsum(seg[:-1] + 1)[:K]
    seg_hi = seg_lo + seg
    hub_rows = seg_hi[:-1]                                      # hub_s = row before seg_s
    rows, cols = [], []
    # Regular rows of seg_s, s >= 1: a window of seg_{s-1}, then hub_s.
    owner = np.repeat(np.arange(1, K + 1), seg[1:])
    r = np.concatenate([np.arange(seg_lo[s], seg_hi[s]) for s in range(1, K + 1)]).astype(np.int64)
    f = (r - seg_lo[owner]) / seg[owner]
    lo, hi = _window(seg_lo[owner - 1], seg_hi[owner - 1], f)
    kr = np.minimum(rng.integers(HUBS_K[0], HUBS_K[1] + 1, r.size) - 1, hi - lo)
    wrow, wcol = _strata(rng, lo, hi, kr)
    m = kr + 1
    _, _, out = _flat(m)
    reg = np.empty(int(out[-1]), dtype=np.int64)
    reg[out[1:] - 1] = hub_rows[owner - 1]
    reg[out[wrow] + (np.arange(wrow.size) - np.repeat(np.cumsum(kr) - kr, kr))] = wcol
    reg_rows = np.repeat(r, m)
    # Hub rows: hub_{s-1} (s >= 2) plus every stride-th row of seg_{s-1}
    # (random parity), at most HUB_MAX_ENTRIES of them.
    hub_entries = {}
    for s in range(1, K + 1):
        a, b = int(seg_lo[s - 1]), int(seg_hi[s - 1])
        stride = max(2, -(-(b - a) // HUB_MAX_ENTRIES))
        parity = int(rng.integers(0, min(stride, b - a)))
        c = np.arange(a + parity, b, stride, dtype=np.int64)
        prev = np.array([] if s == 1 else [hub_rows[s - 2]], dtype=np.int64)
        hub_entries[int(hub_rows[s - 1])] = np.concatenate([prev, c])
    # Merge in row order: hub rows sit between segments.
    order_rows = np.concatenate([reg_rows] + [np.full(c.size, h, dtype=np.int64) for h, c in hub_entries.items()])
    order_cols = np.concatenate([reg] + list(hub_entries.values()))
    perm = np.argsort(order_rows, kind="stable")
    return order_rows[perm], order_cols[perm], int(seg[0])


def _mesh_shape(rng, n):
    if n < 8:
        return max(1, n), 1
    s0 = n ** (1.0 / 3.0)
    gx, gy = (int(max(2, round(s0 * 2.0 ** rng.uniform(-MESH_SPREAD, MESH_SPREAD)))) for _ in range(2))
    while gx * gy > n // 2:                                     # at least two planes
        gx, gy = max(2, gx - 1), max(2, gy - 1)
    return gx, gy


def _mesh_bounds(n):
    if n < 8:
        return max(1, n), max(1, n), 1, 1
    s0 = n ** (1.0 / 3.0)
    lo = max(2, int(math.floor(s0 * 2.0 ** -MESH_SPREAD)))
    hi = max(2, int(math.ceil(s0 * 2.0 ** MESH_SPREAD)))
    return lo, hi, lo, hi


def _mesh(rng, n):
    gx, gy = _mesh_shape(rng, n)
    i = np.arange(n, dtype=np.int64)
    x, y, z = i % gx, (i // gx) % gy, i // (gx * gy)
    offs = [(dx, dy, dz) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
            if (dz, dy, dx) < (0, 0, 0)]
    offs.sort(key=lambda o: o[0] + gx * o[1] + gx * gy * o[2])  # most negative first: ascending columns
    cols, masks = [], []
    for dx, dy, dz in offs:
        valid = (x + dx >= 0) & (x + dx < gx) & (y + dy >= 0) & (y + dy < gy) & (z + dz >= 0)
        cols.append(i + dx + gx * dy + gx * gy * dz)
        masks.append(valid)
    cols, mask = np.stack(cols, axis=1), np.stack(masks, axis=1)
    return np.repeat(i, mask.sum(axis=1)), cols[mask], 1


BUILDERS = {"chain": _chain, "wide": _wide, "hubs": _hubs, "mesh": _mesh}


# The fixed off-diagonal count for (n, family).
def target(family, n):
    if family == "mesh":
        if n < 8:
            return max(0, n - 1)
        # Lower bound of the 27-point count over the allowed grid shapes:
        # 13 per row, minus at most 9 per row on the x faces, 9 on the y
        # faces, 9 per row of the first plane.
        xlo, xhi, ylo, yhi = _mesh_bounds(n)
        lb = 13 * n - 9 * (n // xlo + 1) - 9 * (n // ylo + xhi) - 9 * min(xhi * yhi, n // 2) - 13
        return int(max(n - 1, lb))
    # Fewest and most roots a draw can have: the target is at least one entry
    # per non-root row of any draw, and c * (non-roots) - m sqrt(n) otherwise.
    if family == "chain":
        few = most = min(n, CHAIN_ROOTS)
    elif family == "wide":
        if min(WIDE_LEVELS[1], n // 4) <= 1:
            return 0
        few = most = max(1, n // 10)
    else:
        kmin = min(HUBS[0], (n - 1) // 8)
        if kmin <= 0:
            return 0
        few = 1
        most = int(math.ceil((n - kmin) * SIZE_JITTER[1] / (SIZE_JITTER[0] * kmin + SIZE_JITTER[1]))) + 1
    c, m = TARGET[family]
    return int(max(n - few, math.floor(c * (n - most) - m * math.sqrt(n))))


# Levels of a structure given as flat sorted entries (longest chain ending at
# each row, roots = 0). Plain loop: used by the add fallback (small n) and
# by tests.
def _levels_flat(n, rows, cols):
    starts = np.searchsorted(rows, np.arange(n + 1))
    lev = [0] * n
    c = cols.tolist()
    st = starts.tolist()
    for i in range(n):
        m = -1
        for p in range(st[i], st[i + 1]):
            v = lev[c[p]]
            if v > m:
                m = v
        lev[i] = m + 1
    return np.array(lev, dtype=np.int64)


# Bring the off-diagonal count to exactly `want`, keeping every level.
def _fit(rng, n, rows, cols, want):
    have = rows.size
    if have > want:
        last = np.ones(have, dtype=bool)
        last[:-1] = rows[1:] != rows[:-1]                       # the last entry of each row: kept
        free = np.flatnonzero(~last)
        drop = free[np.argpartition(rng.random(free.size), have - want - 1)[: have - want]]
        keep = np.ones(have, dtype=bool)
        keep[drop] = False
        return rows[keep], cols[keep]
    if have < want:
        level = _levels_flat(n, rows, cols)
        present = set(zip(rows.tolist(), cols.tolist()))
        candidates = np.flatnonzero(level > 0)
        add_r, add_c, tries = [], [], 0
        while len(add_r) < want - have:
            tries += 1
            if tries > 200 * (want - have) + 10000:
                raise ValueError(f"cannot reach {want} entries for n={n}")
            i = int(candidates[rng.integers(0, candidates.size)])
            j = int(rng.integers(0, i))
            if level[j] < level[i] and (i, j) not in present:
                present.add((i, j))
                add_r.append(i)
                add_c.append(j)
        rows = np.concatenate([rows, np.array(add_r, dtype=np.int64)])
        cols = np.concatenate([cols, np.array(add_c, dtype=np.int64)])
        order = np.lexsort((cols, rows))
        return rows[order], cols[order]
    return rows, cols


def structure(rng, n, family):
    rows, cols, _ = BUILDERS[family](rng, n)
    return _fit(rng, n, rows, cols, target(family, n))


# Mixed (variants 8, 9): block-diagonal chain | hubs | mesh, n split in thirds.
def _mixed(rng, n):
    parts = [n // 3, n // 3, n - 2 * (n // 3)]
    rows, cols, base = [], [], 0
    for family, size in zip(("chain", "hubs", "mesh"), parts):
        r, c = structure(rng, size, family)
        rows.append(r + base)
        cols.append(c + base)
        base += size
    return np.concatenate(rows), np.concatenate(cols)


def _rhs(rng, n, kind, roots):
    if kind == 0:
        return rng.uniform(-1.0, 1.0, n)
    b = np.zeros(n)
    spikes = rng.random(n)
    b[spikes < 0.01] = 1.0e3 * rng.choice([-1.0, 1.0], int((spikes < 0.01).sum()))
    small = (spikes >= 0.01) & (spikes < 0.02)
    b[small] = 1.0e-3 * rng.choice([-1.0, 1.0], int(small.sum()))
    b[roots] = 1.0
    return b


def family_of(variant):
    return "mixed" if variant in MIXED else FAMILIES[variant % 4]


# ----------------------------------------------------------------- the chain
# Review 3 (round 3): one call = R chained solves with the same L (the P5
# mechanism, tasks/p5-mpspmv). Step k solves L x_k = b_k, where b_k equals
# b except on the chain rows i = STRIDE * j (j = 0..m-1, m = chain_rows(n)):
#     b_k[STRIDE j] = (b[STRIDE j] + 0.5 z[k, j]) + 0.5 sign(xs[k-1, m-1-j]),
# i.e. the sign of x_{k-1} at the MIRRORED chain row STRIDE (m-1-j);
# sign(x_{-1}) = 0 (term left out at k = 0), sign(+-0) = 0. z is fresh per
# step, so no two right-hand sides are equal (no fixed point to detect), and
# the sign makes the map nonlinear, so the R solves cannot be done as one
# multi-RHS solve or combined from a few.
#
# Why mirrored (round 5, card.md "Review response round 4"): with the old
# local coupling (row i of step k used x_{k-1}[i]) row i of step k needed only
# rows < i of step k and row i of step k-1, so K steps could be pipelined or
# lane-batched through ONE pass over L (a screening agent did exactly that:
# 6.8x against the expert's 2.3x). Mirrored, the FIRST rows of step k need the
# LAST rows of step k-1, which in every timed family sit at (or within a few
# levels of) its deepest level, so step k cannot start until step k-1 is
# (nearly) finished: the critical path of a call is about R x depth (chain,
# wide: exactly R x depth; hubs, mesh: >= 0.96 R x depth; tests check it),
# while the local coupling gave depth + R - 1. A per-row coupling keeps the
# check exact: a candidate's b_k depends only on its own xs[k-1] values, not
# on a sum whose rounding would depend on the summation order. (The "mixed"
# hidden cases are block-diagonal, so there step k's chain block waits only for
# step k-1's mesh block: about R/2 x the chain depth. They are correctness
# cases only, never timed.)
# Outputs: x = x_{R-1} (all n rows) and xs[k, j] = x_k[STRIDE * j] for every
# step (the chain rows; the last row of xs repeats x there). The check
# rebuilds b_k from the candidate's OWN xs[k-1] (as P5 rebuilds x_k from the
# candidate's y_{k-1}), so a legal rounding difference that flips a sign
# near zero changes the next right-hand side for the candidate and the judge
# alike and can never cause a false reject.

STRIDE = 4


def chain_rows(n):
    return (n + STRIDE - 1) // STRIDE


def step_rhs(b, z_k, prev):
    """b_k from b, z[k] and x_{k-1} on the chain rows (`prev` = xs[k-1], None
    for k = 0); chain row j takes the sign of prev[m-1-j] (mirrored). The
    three terms are added in the stated order; sign(+-0) = 0."""
    bk = b.copy()
    head = b[::STRIDE] + 0.5 * z_k
    bk[::STRIDE] = head if prev is None else head + 0.5 * np.sign(prev[::-1])
    return bk


def sample(rng, sizes, params=None):
    n = max(1, int(sizes["nrows"]))
    variant = int(sizes["variant"])
    reps = max(1, int(sizes.get("R", 1)))
    if variant in MIXED:
        rows, cols = _mixed(rng, n)
        kind = variant - MIXED[0]
    else:
        rows, cols = structure(rng, n, FAMILIES[variant % 4])
        kind = (variant // 4) % 2
    lengths = np.bincount(rows, minlength=n).astype(np.int64)
    # Off-diagonal weights w > 0 with sum 1 per row; value -d_i * w.
    d = rng.uniform(0.5, 2.0, n)
    w = rng.uniform(0.25, 1.0, cols.size)
    sums = np.bincount(rows, weights=w, minlength=n)
    off = -d[rows] * w / sums[rows]
    # CSR with the diagonal stored last in each row.
    row_ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lengths + 1, out=row_ptr[1:])
    nnz = int(row_ptr[-1])
    col_idx = np.empty(nnz, dtype=np.int32)
    val = np.empty(nnz)
    diag_pos = row_ptr[1:] - 1
    off_pos = np.ones(nnz, dtype=bool)
    off_pos[diag_pos] = False
    col_idx[off_pos] = cols
    val[off_pos] = off
    col_idx[diag_pos] = np.arange(n, dtype=np.int32)
    val[diag_pos] = d
    b = _rhs(rng, n, kind, lengths == 0)
    z = rng.uniform(-1.0, 1.0, (reps, chain_rows(n)))
    inputs = {"row_ptr": row_ptr, "col_idx": col_idx, "val": val, "b": b, "z": z}
    return inputs, {} if params is None else params, {"nnz": nnz}


# Why: the reference solves R systems per case (every timed repetition), so
# the analysis is done once per case and reused, like a good kernel does.
# Shallow graphs (depth <= n / 64: wide, hubs, mesh) are solved one level at
# a time in numpy (float64 row sums in stored order); deep graphs and small
# cases row by row in Python with a correctly rounded row sum (math.fsum),
# which authoring/oracle_scalar.py checks against exact rational arithmetic.
# Both are well inside the tolerance of each other (tests, tol_margin.py).
class Solver:
    def __init__(self, inputs, scale=None):
        s = {term: 1.0 for term in TERMS} | (scale or {})
        rp, ci, val = inputs["row_ptr"], inputs["col_idx"], inputs["val"]
        n = rp.size - 1
        self.n = n
        diag_pos = rp[1:] - 1
        self.d = s["diagonal"] * val[diag_pos]
        off = np.ones(ci.size, dtype=bool)
        off[diag_pos] = False
        self.lev = levels(inputs)
        depth = int(self.lev.max()) + 1 if n else 0
        self.numpy = n >= 4096 and depth <= n // 64
        offv = -s["coupling"] * val[off]
        offc = ci[off].astype(np.int64)
        counts = np.diff(rp) - 1
        if self.numpy:
            order = np.argsort(self.lev, kind="stable")
            self.rows = order
            self.lstart = np.searchsorted(self.lev[order], np.arange(depth + 1))
            erow = np.repeat(np.arange(n, dtype=np.int64), counts)
            eperm = np.argsort(self.lev[erow], kind="stable")       # entries by level, rows ascending, stored order
            self.ev, self.ec = offv[eperm], offc[eperm]
            self.estart = np.searchsorted(self.lev[erow[eperm]], np.arange(depth + 1))
            # per level: offsets of each row's first entry inside the level's entries
            cnt = counts[order]
            self.seg = []
            for L in range(depth):
                c = cnt[self.lstart[L]:self.lstart[L + 1]]
                first = np.zeros(c.size, dtype=np.int64)
                np.cumsum(c[:-1], out=first[1:])
                self.seg.append((first, bool(np.all(c > 0))))
        else:
            starts = np.concatenate([[0], np.cumsum(counts)]).tolist()
            v, c = offv.tolist(), offc.tolist()
            self.py_rows = [(v[starts[i]:starts[i + 1]], c[starts[i]:starts[i + 1]]) for i in range(n)]
            self.py_d = self.d.tolist()

    def solve(self, bk):
        n = self.n
        if self.numpy:
            x = np.empty(n)
            for L in range(len(self.seg)):
                r = self.rows[self.lstart[L]:self.lstart[L + 1]]
                e0, e1 = self.estart[L], self.estart[L + 1]
                if e1 > e0:
                    first, full = self.seg[L]
                    prod = self.ev[e0:e1] * x[self.ec[e0:e1]]
                    sums = np.add.reduceat(prod, first)
                    if not full:  # rows without off-diagonals (only at level 0, never here in practice)
                        sums = np.where(np.diff(np.append(first, e1 - e0)) > 0, sums, 0.0)
                    x[r] = (bk[r] + sums) / self.d[r]
                else:
                    x[r] = bk[r] / self.d[r]
            return x
        x = [0.0] * n
        g = x.__getitem__
        b, d, fsum = bk.tolist(), self.py_d, math.fsum
        for i, (vs, cs) in enumerate(self.py_rows):
            x[i] = (fsum([b[i], *map(mul, vs, map(g, cs))]) if vs else b[i]) / d[i]
        return np.array(x)


# Why: the float64 reference of the whole chain (x and xs), each step from
# the reference's own previous step. The check (below) uses it as long as
# the candidate's chain signs agree with it, and re-solves otherwise.
def reference(inputs, params, scale=None):
    solver = Solver(inputs, scale)
    b, z = inputs["b"], inputs["z"]
    xs = np.empty_like(z)
    x = None
    for k in range(z.shape[0]):
        x = solver.solve(step_rhs(b, z[k], xs[k - 1] if k else None))
        xs[k] = x[::STRIDE]
    return {"x": x, "xs": xs}


# Largest |got - expected| / (ATOL + RTOL |expected|), and whether it is <= 1.
def _ratio(got, expected):
    if got.size == 0:
        return 0.0
    return float(np.max(np.abs(got - expected) / (ATOL + RTOL * np.abs(expected))))


def check(case, outputs):
    """The correctness rule (the judge's oracle hook): for every step k,
    xs[k] (and x at the last step) within the tolerance of the solve of
    L x_k = b_k, with b_k rebuilt from the candidate's own xs[k-1]. Steps are
    checked in order and the first failing one decides, so a sign that differs
    from the reference's can only come from a value within the tolerance of
    zero; that step is then re-solved with the candidate's signs. Finally the
    last xs row must equal x on the chain rows (the spec's copy)."""
    inp, ref = case.inputs, case.reference
    x, xs = outputs["x"], outputs["xs"]
    b, z = inp["b"], inp["z"]
    reps = z.shape[0]
    solver, resolved, worst = None, 0, 0.0
    for k in range(reps):
        exp_x = ref["x"] if k == reps - 1 else None
        exp_xs = ref["xs"][k]
        if k and not np.array_equal(np.sign(xs[k - 1]), np.sign(ref["xs"][k - 1])):
            solver = solver or Solver(inp)
            xk = solver.solve(step_rhs(b, z[k], xs[k - 1]))
            exp_xs, exp_x = xk[::STRIDE], xk
            resolved += 1
        r = _ratio(xs[k], exp_xs)
        if k == reps - 1:
            r = max(r, _ratio(x, exp_x))
        worst = max(worst, r)
        if not r <= 1.0:
            return False, {"failed_step": k, "steps": reps, "worst_ratio": r, "resolved_steps": resolved}
    # The last xs row is a copy of x on the chain rows (spec.md, Data:
    # xs[k*m + j] = x_k[4 j], the last step included). Each was compared with
    # the reference on its own above, so without this the two copies could
    # differ by up to about two tolerance units (OPEN_WORK item 15, 4 Dec
    # 2026). Equal values, not equal bits: -0.0 and +0.0 are the same value.
    if not np.array_equal(xs[reps - 1], x[::STRIDE]):
        return False, {"failed_step": reps - 1, "steps": reps, "worst_ratio": worst, "resolved_steps": resolved,
                       "last_xs_row_differs_from_x": True}
    return True, {"steps": reps, "worst_ratio": worst, "resolved_steps": resolved}


# Levels (longest chain ending at each row, roots = 0). Used by tests and
# authoring only: depth = levels.max() + 1.
def levels(inputs):
    row_ptr = inputs["row_ptr"].tolist()
    col = inputs["col_idx"].tolist()
    n = len(row_ptr) - 1
    lev = [0] * n
    for i in range(n):
        m = -1
        for p in range(row_ptr[i], row_ptr[i + 1] - 1):
            v = lev[col[p]]
            if v > m:
                m = v
        lev[i] = m + 1
    return np.array(lev, dtype=np.int64)
