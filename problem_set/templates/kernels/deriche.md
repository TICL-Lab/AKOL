title: a recursive image filter
args: alpha:f64, imgIn:f64*, imgOut:f64*, W:i64, H:i64
tolerance: Float64 outputs must satisfy `|x - ref| <= a + 1e-9 * |ref|` for every element. Here `a` is at least 1e-11, plus a small allowance for reordered sums. NaN or infinity where the reference has none is a failure.
precision: Keep every floating-point value that affects the result in Float64.
forbidden: This covers library recursive-filter routines.
---
Filter the W x H image `x = imgIn`. The coefficients come from `alpha`, exactly as written:

    k  = (1 - exp(-alpha))^2 / (1 + 2*alpha*exp(-alpha) - exp(2*alpha))
    a1 = k                                  a2 = k * exp(-alpha) * (alpha - 1)
    a3 = k * exp(-alpha) * (alpha + 1)      a4 = -k * exp(-2*alpha)
    b1 = 2^(-alpha)                         b2 = -exp(-2*alpha)

**First pass,** for every `i`, along `j`. Values of `x`, `y1` and `y2` outside the image count as zero:

    y1[i,j] = a1*x[i,j]   + a2*x[i,j-1] + b1*y1[i,j-1] + b2*y1[i,j-2]      j = 0 .. H-1
    y2[i,j] = a3*x[i,j+1] + a4*x[i,j+2] + b1*y2[i,j+1] + b2*y2[i,j+2]      j = H-1 .. 0
    t[i,j]  = y1[i,j] + y2[i,j]

**Second pass,** for every `j`: apply the same two recurrences along `i` (0 .. W-1) with `t` as the input, and store `y1 + y2` in `imgOut`.

- `imgIn` must not change.
- `alpha` is between 0.25 and 0.5.

**Maximum size:** W = 21515, H = 12102.
