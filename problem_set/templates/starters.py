"""The naive starting versions, written once. ../make_starters.py turns each into all eight tracks.

A kernel's unannotated parameters are its grid indices: one thread per index value. Arrays are flat and row-major.
f8/i8/i4 are arrays the kernel reads; f8w/i8w/i4w are arrays it writes. `@scalar` marks kernels whose threads follow
different paths, so Triton runs one program per index instead of a vector of them. `host` functions launch the kernels."""

# --- jacobi_2d: one thread per interior cell, one launch per sweep.
def sweep(i, j, A: f8, B: f8w, N: i64):
    p: i64 = (i + 1) * N + j + 1
    B[p] = 0.2 * (A[p] + A[p - 1] + A[p + 1] + A[p + N] + A[p - N])

def jacobi_2d(A, B, N, TSTEPS):
    for t in range(0, TSTEPS):
        launch(sweep, (N - 2, N - 2), A, B, N)
        launch(sweep, (N - 2, N - 2), B, A, N)

# --- azimint_hist: split the points into CHUNKS pieces; each thread handles one piece, then the pieces are combined.
@scalar
def chunk_range(c, radius: f8, ends: f8w, size: i64, N: i64):
    lo: f64 = radius[0]
    hi: f64 = radius[0]
    first: i64 = c * size
    last: i64 = where(first + size < N, first + size, N)
    for p in range(first, last):
        r: f64 = radius[p]
        lo = where(r < lo, r, lo)
        hi = where(r > hi, r, hi)
    ends[2 * c] = lo
    ends[2 * c + 1] = hi

@scalar
def full_range(one, ends: f8, limits: f8w, CHUNKS: i64):
    lo: f64 = ends[0]
    hi: f64 = ends[1]
    for c in range(1, CHUNKS):
        a: f64 = ends[2 * c]
        b: f64 = ends[2 * c + 1]
        lo = where(a < lo, a, lo)
        hi = where(b > hi, b, hi)
    limits[0] = lo
    limits[1] = hi

@scalar
def chunk_histogram(c, data: f8, radius: f8, limits: f8, sums: f8w, counts: f8w, size: i64, N: i64, npt: i64):
    lo: f64 = limits[0]
    width: f64 = (limits[1] - lo) / f64(npt)
    for b in range(0, npt):
        sums[c * npt + b] = 0.0
        counts[c * npt + b] = 0.0
    first: i64 = c * size
    last: i64 = where(first + size < N, first + size, N)
    for p in range(first, last):
        r: f64 = radius[p]
        guess: i64 = i64((r - lo) / width)
        slot: i64 = where(guess < npt - 1, guess, npt - 1)
        if r < lo + f64(slot) * width:
            slot = slot - 1
        if slot < npt - 1:
            if r >= lo + f64(slot + 1) * width:
                slot = slot + 1
        q: i64 = c * npt + slot
        sums[q] = sums[q] + data[p]
        counts[q] = counts[q] + 1.0

def combine(b, sums: f8, counts: f8, out: f8w, CHUNKS: i64, npt: i64):
    s: f64 = 0.0
    n: f64 = 0.0
    for c in range(0, CHUNKS):
        s = s + sums[c * npt + b]
        n = n + counts[c * npt + b]
    out[b] = s / n

def azimint_hist(data, out, radius, N, npt):
    CHUNKS = 4096
    size = (N + CHUNKS - 1) // CHUNKS
    ends = alloc(f64, 2 * CHUNKS)
    limits = alloc(f64, 2)
    sums = alloc(f64, CHUNKS * npt)
    counts = alloc(f64, CHUNKS * npt)
    launch(chunk_range, (CHUNKS,), radius, ends, size, N)
    launch(full_range, (1,), ends, limits, CHUNKS)
    launch(chunk_histogram, (CHUNKS,), data, radius, limits, sums, counts, size, N, npt)
    launch(combine, (npt,), sums, counts, out, CHUNKS, npt)

# --- gemver: one launch per line of the definition.
def rank_two_update(i, j, A: f8w, u1: f8, u2: f8, v1: f8, v2: f8, N: i64):
    A[i * N + j] = A[i * N + j] + u1[i] * v1[j] + u2[i] * v2[j]

def transposed_product(i, A: f8, x: f8w, y: f8, z: f8, N: i64, beta: f64):
    s: f64 = 0.0
    for j in range(0, N):
        s = s + A[j * N + i] * y[j]
    x[i] = x[i] + beta * s + z[i]

def product(i, A: f8, w: f8w, x: f8, N: i64, alpha: f64):
    s: f64 = 0.0
    for j in range(0, N):
        s = s + A[i * N + j] * x[j]
    w[i] = w[i] + alpha * s

def gemver(A, u1, u2, v1, v2, w, x, y, z, N, alpha, beta):
    launch(rank_two_update, (N, N), A, u1, u2, v1, v2, N)
    launch(transposed_product, (N,), A, x, y, z, N, beta)
    launch(product, (N,), A, w, x, N, alpha)

# --- gramschmidt: four launches per column.
@scalar
def column_norm(one, A: f8, R: f8w, k: i64, M: i64, N: i64):
    s: f64 = 0.0
    for i in range(0, M):
        a: f64 = A[i * N + k]
        s = s + a * a
    R[k * N + k] = sqrt(s)

def scale_column(i, A: f8, Q: f8w, R: f8, k: i64, N: i64):
    Q[i * N + k] = A[i * N + k] / R[k * N + k]

def project(c, A: f8, Q: f8, R: f8w, k: i64, M: i64, N: i64):
    j: i64 = k + 1 + c
    s: f64 = 0.0
    for i in range(0, M):
        s = s + Q[i * N + k] * A[i * N + j]
    R[k * N + j] = s

def subtract(i, c, A: f8w, Q: f8, R: f8, k: i64, N: i64):
    j: i64 = k + 1 + c
    A[i * N + j] = A[i * N + j] - Q[i * N + k] * R[k * N + j]

def gramschmidt(A, Q, R, M, N):
    for k in range(0, N):
        launch(column_norm, (1,), A, R, k, M, N)
        launch(scale_column, (M,), A, Q, R, k, N)
        if k + 1 < N:
            launch(project, (N - k - 1,), A, Q, R, k, M, N)
            launch(subtract, (M, N - k - 1), A, Q, R, k, N)

# --- deriche: one thread per image line, first along j and then along i. Lines start `across` apart, pixels `along` apart.
def filter_line(i, src: f8, dst: f8w, length: i64, across: i64, along: i64, a1: f64, a2: f64, a3: f64, a4: f64, b1: f64, b2: f64):
    x1: f64 = 0.0
    y1: f64 = 0.0
    y2: f64 = 0.0
    for p in range(0, length):
        x0: f64 = src[i * across + p * along]
        y0: f64 = a1 * x0 + a2 * x1 + b1 * y1 + b2 * y2
        dst[i * across + p * along] = y0
        x1 = x0
        y2 = y1
        y1 = y0
    r1: f64 = 0.0
    r2: f64 = 0.0
    s1: f64 = 0.0
    s2: f64 = 0.0
    for m in range(0, length):
        q: i64 = i * across + (length - 1 - m) * along
        s0: f64 = a3 * r1 + a4 * r2 + b1 * s1 + b2 * s2
        dst[q] = dst[q] + s0
        r2 = r1
        r1 = src[q]
        s2 = s1
        s1 = s0

def deriche(imgIn, imgOut, H, W, alpha):
    e = exp(-alpha)
    k = (1.0 - e) * (1.0 - e) / (1.0 + 2.0 * alpha * e - exp(2.0 * alpha))
    a2 = k * e * (alpha - 1.0)
    a3 = k * e * (alpha + 1.0)
    a4 = -k * exp(-2.0 * alpha)
    b1 = pow(2.0, -alpha)
    b2 = -exp(-2.0 * alpha)
    t = alloc(f64, W * H)
    launch(filter_line, (W,), imgIn, t, H, H, 1, k, a2, a3, a4, b1, b2)
    launch(filter_line, (H,), t, imgOut, W, 1, H, k, a2, a3, a4, b1, b2)

# --- nussinov: one launch per diagonal, j = i + d.
def diagonal(i, seq: i4, table: i4w, d: i64, N: i64, complement_sum: i64, bonus: i64):
    j: i64 = i + d
    pair: i64 = i64(seq[i]) + i64(seq[j])
    gain: i32 = i32(where(pair == complement_sum, bonus, 0))
    best: i32 = max(table[i * N + j], table[i * N + j - 1])
    best = max(best, table[(i + 1) * N + j])
    best = max(best, table[(i + 1) * N + j - 1] + gain)
    for m in range(1, d):
        best = max(best, table[i * N + i + m] + table[(i + m + 1) * N + j])
    table[i * N + j] = best

def nussinov(seq, table, N, complement_sum, pair_bonus):
    if 1 < N:
        launch(diagonal, (N - 1,), seq, table, 1, N, complement_sum, 0)
    for d in range(2, N):
        launch(diagonal, (N - d,), seq, table, d, N, complement_sum, pair_bonus)

# --- trisolv: solve one unknown, then remove it from every later row.
def copy_vector(i, b: f8, r: f8w):
    r[i] = b[i]

@scalar
def solve_row(one, L: f8, r: f8, x: f8w, j: i64, N: i64):
    x[j] = r[j] / L[j * N + j]

def eliminate(c, L: f8, r: f8w, x: f8, j: i64, N: i64):
    i: i64 = j + 1 + c
    r[i] = r[i] - L[i * N + j] * x[j]

def trisolv(L, b, x, N):
    r = alloc(f64, N)
    launch(copy_vector, (N,), b, r)
    for j in range(0, N):
        launch(solve_row, (1,), L, r, x, j, N)
        if j + 1 < N:
            launch(eliminate, (N - j - 1,), L, r, x, j, N)

# --- spgemm_hash: one thread per row keeps a sorted list of the columns found so far.
@scalar
def row_bound(i, A_indices: i8, A_indptr: i8, B_indptr: i8, bound: i8w, N: i64):
    n: i64 = 0
    for p in range(A_indptr[i], A_indptr[i + 1]):
        j: i64 = A_indices[p]
        n = n + B_indptr[j + 1] - B_indptr[j]
    bound[i] = where(n < N, n, N)

@scalar
def running_sum(one, counts: i8, starts: i8w, M: i64):
    total: i64 = 0
    starts[0] = 0
    for i in range(0, M):
        total = total + counts[i]
        starts[i + 1] = total

@scalar
def row_columns(i, A_indices: i8, A_indptr: i8, B_indices: i8, B_indptr: i8, starts: i8, found: i8w, counts: i8w):
    base: i64 = starts[i]
    n: i64 = 0
    for p in range(A_indptr[i], A_indptr[i + 1]):
        j: i64 = A_indices[p]
        for q in range(B_indptr[j], B_indptr[j + 1]):
            c: i64 = B_indices[q]
            lo: i64 = 0
            hi: i64 = n
            for probe in range(0, 32):
                if lo < hi:
                    mid: i64 = (lo + hi) // 2
                    if found[base + mid] < c:
                        lo = mid + 1
                    else:
                        hi = mid
            fresh: i64 = 1
            if lo < n:
                if found[base + lo] == c:
                    fresh = 0
            if fresh == 1:
                for m in range(0, n - lo):
                    found[base + n - m] = found[base + n - m - 1]
                found[base + lo] = c
                n = n + 1
    counts[i] = n

@scalar
def copy_row(i, found: i8, starts: i8, C_indptr: i8, C_indices: i8w):
    first: i64 = C_indptr[i]
    for p in range(0, C_indptr[i + 1] - first):
        C_indices[first + p] = found[starts[i] + p]

def spgemm_hash(A_indices, A_indptr, B_indices, B_indptr, C_indices, C_indptr, K, M, N, nnz_A, nnz_B, nnz_C_cap):
    counts = alloc(i64, M)
    starts = alloc(i64, M + 1)
    found = alloc(i64, nnz_C_cap)
    launch(row_bound, (M,), A_indices, A_indptr, B_indptr, counts, N)
    launch(running_sum, (1,), counts, starts, M)
    launch(row_columns, (M,), A_indices, A_indptr, B_indices, B_indptr, starts, found, counts)
    launch(running_sum, (1,), counts, C_indptr, M)
    launch(copy_row, (M,), found, starts, C_indptr, C_indices)
