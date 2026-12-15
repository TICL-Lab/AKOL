title: a QR factorization
args: A:f64*, Q:f64*, R:f64*, M:i64, N:i64
symbol: gramschmidt_fp64
pyname: kernel
pyargs: A Q R N
derive: M=A.shape[0]
outputs: A Q R
tolerance: Every element must satisfy `|x - ref| <= a + 1e-9 * |ref|`, where `a` is at least 1e-11 and grows slightly with the length of the sums. The error of each whole output is also limited to about 1e-9 of its size. NaN and infinity must appear exactly where the reference has them.
precision: Keep every floating-point value that affects the result in Float64.
forbidden: This covers cuSOLVER, MAGMA, and the QR, Cholesky and matrix-product routines of cuBLAS, CUDA.jl and PyTorch.
---
Factorize the M x N matrix `A` (M >= N) into `Q` and `R`. For `k = 0 .. N-1`, in order:

    R[k,k] = sqrt(sum over i of A[i,k]^2)
    Q[i,k] = A[i,k] / R[k,k]                        for all i
    R[k,j] = sum over i of Q[i,k] * A[i,j]          for all j > k
    A[i,j] = A[i,j] - Q[i,k] * R[k,j]               for all i, and all j > k

- `A` and `Q` are M x N and `R` is N x N.
- `Q`, `R` and the final `A` are all outputs. Entries of `R` below the diagonal keep their input value.
- `A` has full column rank.

**Maximum size:** M = 3290, N = 2820.
