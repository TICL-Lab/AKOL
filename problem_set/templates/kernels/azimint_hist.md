title: a weighted histogram average
args: data:f64*, radius:f64*, out:f64*, N:i64, npt:i64
symbol: azimint_hist_fp64
pyname: azimint_hist
pyargs: data radius npt out
derive: N=data.size
outputs: out
tolerance: Every element must satisfy `|x - ref| <= a + 1e-9 * |ref|`, where `a` is at least 1e-11 and grows slightly with the length of the sums. The error of each whole output is also limited to about 1e-9 of its size. NaN and infinity must appear exactly where the reference has them.
precision: Keep every floating-point value that affects the result in Float64.
forbidden: This covers CUB and Thrust histograms, `torch.histc`, `torch.bincount`, and the `tl.histogram` primitive.
---
Average `data` over equal-width bins of `radius`:

    rmin, rmax = minimum and maximum of radius
    edge[b]    = rmin + b * ((rmax - rmin) / npt)   for b < npt,   edge[npt] = rmax
    out[b]     = (sum of data[p] in bin b) / (number of points p in bin b)

- Point `p` is in bin `b` when `edge[b] <= radius[p] < edge[b+1]`. The last bin also includes `rmax`.
- The edges are Float64 values computed as written. A point on or next to an edge must land in the bin this rule gives.
- `data` and `radius` have N values and are in no particular order. They must not change.
- A bin with no points gives NaN.

**Maximum size:** N = 260381892, npt = 1000.
