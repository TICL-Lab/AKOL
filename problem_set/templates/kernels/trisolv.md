title: a dense triangular solve
args: L:f64*, x:f64*, b:f64*, N:i64
tolerance: Float64 outputs must satisfy `|x - ref| <= a + 1e-9 * |ref|` for every element. Here `a` is at least 1e-11, plus a small allowance for reordered sums. NaN or infinity where the reference has none is a failure.
precision: Keep every floating-point value that affects the result in Float64.
forbidden: This covers the triangular-solve and matrix-vector routines of cuBLAS, cuSOLVER, CUDA.jl and PyTorch.
---
Solve `L x = b` by forward substitution. For `i = 0 .. N-1`, in order:

    x[i] = (b[i] - sum over j < i of L[i,j] * x[j]) / L[i,i]

- `L` is N x N. Only its diagonal and the part below it are used. Entries above the diagonal are not zero and must be ignored.
- `x` is the output, and its input values are meaningless. `L` and `b` must not change.
- No diagonal entry is zero.

**Maximum size:** N = 23169.
