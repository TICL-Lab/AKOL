title: a matrix update followed by two matrix-vector products
args: alpha:f64, beta:f64, A:f64*, u1:f64*, v1:f64*, u2:f64*, v2:f64*, w:f64*, x:f64*, y:f64*, z:f64*, N:i64
symbol: gemver_fp64
pyname: kernel
pyargs: alpha beta A u1 v1 u2 v2 w x y z
derive: N=A.shape[0]
outputs: A x w
tolerance: Every element must satisfy `|x - ref| <= a + 1e-9 * |ref|`, where `a` is at least 1e-11 and grows slightly with the length of the sums. The error of each whole output is also limited to about 1e-9 of its size. NaN and infinity must appear exactly where the reference has them.
precision: Keep every floating-point value that affects the result in Float64.
forbidden: This covers cuBLAS, its Julia wrappers and PyTorch matrix operations.
---
Compute, in this order:

    A[i,j] = A[i,j] + u1[i] * v1[j] + u2[i] * v2[j]            for all i, j
    x[i]   = x[i] + beta * (sum over j of A[j,i] * y[j]) + z[i]     for all i
    w[i]   = w[i] + alpha * (sum over j of A[i,j] * x[j])           for all i

- `A` is N x N and the vectors have N values.
- The second line uses the updated `A`. The third uses the updated `A` and the updated `x`.
- `A`, `x` and `w` are outputs. `x` and `w` may start nonzero.

**Maximum size:** N = 23166.
