title: a dense triangular solve
args: L:f64*, x:f64*, b:f64*, N:i64
symbol: trisolv_fp64
pyname: kernel
pyargs: L x b N
outputs: x
tolerance: Every element must satisfy `|x - ref| <= a + 1e-9 * |ref|`, where `a` is at least 1e-11 and grows slightly with the length of the sums. The error of each whole output is also limited to about 1e-9 of its size. NaN and infinity must appear exactly where the reference has them.
precision: Keep every floating-point value that affects the result in Float64.
forbidden: This covers the triangular-solve and matrix-vector routines of cuBLAS, cuSOLVER, CUDA.jl and PyTorch.
---
Solve `L x = b` by forward substitution. For `i = 0 .. N-1`, in order:

    x[i] = (b[i] - sum over j < i of L[i,j] * x[j]) / L[i,i]

- `L` is N x N. Only its diagonal and the part below it are used. Entries above the diagonal are not zero and must be ignored.
- `x` is the output, and its input values are meaningless. `L` and `b` must not change.
- No diagonal entry is zero.

**Maximum size:** N = 23169.
