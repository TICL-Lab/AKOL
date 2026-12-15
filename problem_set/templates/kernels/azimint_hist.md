title: a weighted histogram average
args: data:f64*, radius:f64*, out:f64*, N:i64, npt:i64
tolerance: Float64 outputs must satisfy `|x - ref| <= a + 1e-9 * |ref|` for every element. Here `a` is at least 1e-11, plus a small allowance for reordered sums. NaN or infinity where the reference has none is a failure.
precision: Keep every floating-point value that affects the result in Float64.
forbidden: This covers CUB and Thrust histograms, `torch.histc`, `torch.bincount`, and the `tl.histogram` primitive.
---
Average `data` over equal-width bins of `radius`:

    rmin, rmax = minimum and maximum of radius
    edge[b]    = rmin + b * (rmax - rmin) / npt   for b < npt,   edge[npt] = rmax
    out[b]     = (sum of data[p] in bin b) / (number of points p in bin b)

- Point `p` is in bin `b` when `edge[b] <= radius[p] < edge[b+1]`. The last bin also includes `rmax`.
- The edges are Float64 values computed as written. A point on or next to an edge must land in the bin this rule gives.
- `data` and `radius` have N values and are in no particular order. They must not change.
- Every bin contains at least one point.

**Maximum size:** N = 260381892, npt = 1000.
