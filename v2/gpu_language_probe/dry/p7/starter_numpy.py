# Dry-run stand-in for a P7 kernel (CPU, numpy): levels once per call, then
# each step level by level. Same interface as the GPU files (numpy arrays).
import numpy as np


def sptrsv(row_ptr, col_idx, val, b, z, n, R, x, xs):
    m = (n + 3) // 4
    diag = row_ptr[1:] - 1
    counts = np.diff(row_ptr) - 1
    rp, ci = row_ptr.tolist(), col_idx.tolist()
    lev = [0] * n
    for i in range(n):
        mx = -1
        for p in range(rp[i], rp[i + 1] - 1):
            if lev[ci[p]] > mx:
                mx = lev[ci[p]]
        lev[i] = mx + 1
    lev = np.array(lev)
    off = np.ones(col_idx.size, bool); off[diag] = False
    erow = np.repeat(np.arange(n), counts)
    ecol, ev = col_idx[off].astype(np.int64), val[off]
    order = np.argsort(lev, kind="stable")
    eord = np.argsort(lev[erow], kind="stable")
    erow, ecol, ev = erow[eord], ecol[eord], ev[eord]
    ls = np.searchsorted(lev[order], np.arange(lev.max() + 2))
    es = np.searchsorted(lev[erow], np.arange(lev.max() + 2))
    d = val[diag]
    for k in range(R):
        bk = b.copy()
        head = b[::4] + 0.5 * z[k * m:(k + 1) * m]
        bk[::4] = head if k == 0 else head + 0.5 * np.sign(xs[(k - 1) * m:k * m][::-1])
        for L in range(len(ls) - 1):
            rows = order[ls[L]:ls[L + 1]]
            s = np.zeros(n)
            e0, e1 = es[L], es[L + 1]
            np.add.at(s, erow[e0:e1], ev[e0:e1] * x[ecol[e0:e1]])
            x[rows] = (bk[rows] - s[rows]) / d[rows]
        xs[k * m:(k + 1) * m] = x[::4]
