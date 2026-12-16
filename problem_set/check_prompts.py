#!/usr/bin/env python3
"""Check the prompts' formulas against the pinned HPCAgent-Bench kernels on tiny inputs (needs numpy).

  check_prompts.py [--repo <HPCAgent-Bench clone>]     default: the copy in ../third_party/HPCAgent-Bench

Each function below is a direct loop version of what templates/kernels/<name>.md says. CPU only, a few seconds."""

import argparse
import importlib.util
import json
import pathlib
from math import exp

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent


def gemm(al, be, C, A, B):
    for i in range(C.shape[0]):
        for j in range(C.shape[1]):
            C[i, j] = be * C[i, j] + al * sum(A[i, k] * B[k, j] for k in range(B.shape[0]))


def jacobi_2d(T, A, B):
    n = len(A)
    for _ in range(T):
        for X, Y in ((A, B), (B, A)):
            for i in range(1, n - 1):
                for j in range(1, n - 1):
                    Y[i, j] = 0.2 * (
                        X[i, j] + X[i, j - 1] + X[i, j + 1] + X[i + 1, j] + X[i - 1, j]
                    )


def azimint_hist(data, radius, npt, out):
    lo, hi = radius.min(), radius.max()
    e = [lo + b * ((hi - lo) / npt) for b in range(npt)] + [hi]
    for b in range(npt):
        m = [
            p
            for p in range(len(data))
            if e[b] <= radius[p] and (radius[p] < e[b + 1] or b == npt - 1)
        ]
        out[b] = sum(data[p] for p in m) / len(m)


def gemver(al, be, A, u1, v1, u2, v2, w, x, y, z):
    n = len(w)
    R = range(n)
    for i in R:
        for j in R:
            A[i, j] = A[i, j] + u1[i] * v1[j] + u2[i] * v2[j]
    for i in R:
        x[i] = x[i] + be * sum(A[j, i] * y[j] for j in R) + z[i]
    for i in R:
        w[i] = w[i] + al * sum(A[i, j] * x[j] for j in R)


def gramschmidt(A, Q, R, N):
    M = len(A)
    for k in range(N):
        R[k, k] = sum(A[i, k] ** 2 for i in range(M)) ** 0.5
        for i in range(M):
            Q[i, k] = A[i, k] / R[k, k]
        for j in range(k + 1, N):
            R[k, j] = sum(Q[i, k] * A[i, j] for i in range(M))
        for i in range(M):
            for j in range(k + 1, N):
                A[i, j] = A[i, j] - Q[i, k] * R[k, j]


def deriche(al, x, out, H, W):
    k = (1 - exp(-al)) ** 2 / (1 + 2 * al * exp(-al) - exp(2 * al))
    a1 = k
    a2 = k * exp(-al) * (al - 1)
    a3 = k * exp(-al) * (al + 1)
    a4 = -k * exp(-2 * al)
    b1 = 2 ** (-al)
    b2 = -exp(-2 * al)

    def line(v):
        n = len(v)
        g = lambda u, i: u[i] if 0 <= i < n else 0.0
        y1 = np.zeros(n)
        y2 = np.zeros(n)
        for j in range(n):
            y1[j] = a1 * v[j] + a2 * g(v, j - 1) + b1 * g(y1, j - 1) + b2 * g(y1, j - 2)
        for j in range(n - 1, -1, -1):
            y2[j] = a3 * g(v, j + 1) + a4 * g(v, j + 2) + b1 * g(y2, j + 1) + b2 * g(y2, j + 2)
        return y1 + y2

    t = np.array([line(x[i]) for i in range(W)])
    for j in range(H):
        out[:, j] = line(t[:, j])


def nussinov(N, seq, t, cs, pb):
    for i in range(N - 1, -1, -1):
        for j in range(i + 1, N):
            m = pb if j > i + 1 and seq[i] + seq[j] == cs else 0
            t[i, j] = max(
                [t[i, j], t[i, j - 1], t[i + 1, j], t[i + 1, j - 1] + m]
                + [t[i, k] + t[k + 1, j] for k in range(i + 1, j)]
            )


def trisolv(L, x, b, N):
    for i in range(N):
        x[i] = (b[i] - sum(L[i, j] * x[j] for j in range(i))) / L[i, i]


def spgemm_hash(Ai, Ap, Bi, Bp, N, M, Ci, Cp):
    n = 0
    Cp[0] = 0
    for i in range(M):
        for c in sorted({c for j in Ai[Ap[i] : Ap[i + 1]] for c in Bi[Bp[j] : Bp[j + 1]]}):
            Ci[n] = c
            n += 1
        Cp[i + 1] = n


def csr(r, m, k, d):
    rows = [r.permutation(k)[: r.integers(0, d)] for _ in range(m)]
    return np.concatenate(rows).astype(np.int64), np.cumsum([0] + [len(x) for x in rows]).astype(
        np.int64
    )


def inputs(r):
    u = lambda *s: r.random(s)
    A = u(17, 17)
    J = u(19, 19)
    n = 23
    Ai, Ap = csr(r, 40, 30, 9)
    Bi, Bp = csr(r, 30, 50, 9)
    return {
        "gemm": (1.5, 1.2, u(7, 9), u(7, 11), u(11, 9)),
        "jacobi_2d": (4, J, J.copy()),
        "azimint_hist": (u(3000), u(3000), 20, np.zeros(20)),
        "gemver": (1.5, 1.2, A, *[u(17) for _ in range(8)]),
        "gramschmidt": (u(15, 12), np.zeros((15, 12)), np.zeros((12, 12)), 12),
        "deriche": (0.25, u(13, 17), np.zeros((13, 17)), 17, 13),
        "nussinov": (40, r.integers(0, 4, 40).astype(np.int32), np.zeros((40, 40), np.int32), 3, 1),
        "trisolv": (u(n, n) + 4 * n * np.eye(n), np.full(n, -999.0), u(n), n),
        "spgemm_hash": (Ai, Ap, Bi, Bp, 50, 40, np.full(4000, -1), np.zeros(41, np.int64)),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=HERE.parent / "third_party" / "HPCAgent-Bench")
    a = ap.parse_args()
    bad = 0
    for p in json.loads((HERE / "problems.json").read_text())["problems"]:
        n = p["name"]
        f = pathlib.Path(a.repo) / next(
            x["path"] for x in p["hpcagent_bench"]["files"] if x["role"] == "kernel definition"
        )
        sp = importlib.util.spec_from_file_location(n, f)
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        ref = getattr(m, "kernel", None) or getattr(m, n)
        ok = True
        for seed in range(3):
            x = inputs(np.random.default_rng(seed))[n]
            y = [v.copy() if isinstance(v, np.ndarray) else v for v in x]
            ref(*x)
            globals()[n](*y)
            ok &= all(
                np.array_equal(s, t)
                if s.dtype.kind == "i"
                else np.allclose(s, t, rtol=1e-10, atol=1e-12)
                for s, t in zip(x, y)
                if isinstance(s, np.ndarray)
            )
        print(n, "ok" if ok else "DIFFERS")
        bad += not ok
    raise SystemExit(bool(bad))
