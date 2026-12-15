import warp as wp

wp.init()

# Split the points into CHUNKS pieces; each thread handles one piece, then the pieces are combined.
@wp.kernel
def chunk_range(radius: wp.array(dtype=wp.float64), ends: wp.array(dtype=wp.float64), size: wp.int32, N: wp.int32):
    c = wp.tid()
    lo = radius[0]
    hi = radius[0]
    first = c * size
    last = wp.where(first + size < N, first + size, N)
    for p in range(first, last):
        r = radius[p]
        lo = wp.where(r < lo, r, lo)
        hi = wp.where(r > hi, r, hi)
    ends[2 * c] = lo
    ends[2 * c + 1] = hi

@wp.kernel
def full_range(ends: wp.array(dtype=wp.float64), limits: wp.array(dtype=wp.float64), CHUNKS: wp.int32):
    lo = ends[0]
    hi = ends[1]
    for c in range(1, CHUNKS):
        a = ends[2 * c]
        b = ends[2 * c + 1]
        lo = wp.where(a < lo, a, lo)
        hi = wp.where(b > hi, b, hi)
    limits[0] = lo
    limits[1] = hi

@wp.kernel
def chunk_histogram(data: wp.array(dtype=wp.float64), radius: wp.array(dtype=wp.float64), limits: wp.array(dtype=wp.float64), sums: wp.array(dtype=wp.float64), counts: wp.array(dtype=wp.float64), size: wp.int32, N: wp.int32, npt: wp.int32):
    c = wp.tid()
    lo = limits[0]
    width = (limits[1] - lo) / wp.float64(npt)
    for b in range(npt):
        sums[c * npt + b] = wp.float64(0.0)
        counts[c * npt + b] = wp.float64(0.0)
    first = c * size
    last = wp.where(first + size < N, first + size, N)
    for p in range(first, last):
        r = radius[p]
        guess = wp.int32((r - lo) / width)
        slot = int(wp.where(guess < npt - 1, guess, npt - 1))
        if r < lo + wp.float64(slot) * width:
            slot = slot - 1
        if slot < npt - 1:
            if r >= lo + wp.float64(slot + 1) * width:
                slot = slot + 1
        q = c * npt + slot
        sums[q] = sums[q] + data[p]
        counts[q] = counts[q] + wp.float64(1.0)

@wp.kernel
def combine(sums: wp.array(dtype=wp.float64), counts: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64), CHUNKS: wp.int32, npt: wp.int32):
    b = wp.tid()
    s = wp.float64(0.0)
    n = wp.float64(0.0)
    for c in range(CHUNKS):
        s = s + sums[c * npt + b]
        n = n + counts[c * npt + b]
    out[b] = s / n

def azimint_hist(data, radius, npt, out):
    N = data.size
    data = wp.array(ptr=data.data.ptr, shape=data.size, dtype=wp.float64, device="cuda:0")
    out = wp.array(ptr=out.data.ptr, shape=out.size, dtype=wp.float64, device="cuda:0")
    radius = wp.array(ptr=radius.data.ptr, shape=radius.size, dtype=wp.float64, device="cuda:0")
    CHUNKS = 4096
    size = (N + CHUNKS - 1) // CHUNKS
    ends = wp.empty(2 * CHUNKS, dtype=wp.float64, device="cuda:0")
    limits = wp.empty(2, dtype=wp.float64, device="cuda:0")
    sums = wp.empty(CHUNKS * npt, dtype=wp.float64, device="cuda:0")
    counts = wp.empty(CHUNKS * npt, dtype=wp.float64, device="cuda:0")
    wp.launch(chunk_range, dim=CHUNKS, inputs=[radius, ends, size, N], device="cuda:0")
    wp.launch(full_range, dim=1, inputs=[ends, limits, CHUNKS], device="cuda:0")
    wp.launch(chunk_histogram, dim=CHUNKS, inputs=[data, radius, limits, sums, counts, size, N, npt], device="cuda:0")
    wp.launch(combine, dim=npt, inputs=[sums, counts, out, CHUNKS, npt], device="cuda:0")
