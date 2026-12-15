title: a dense matrix product
args: alpha:f64, beta:f64, C:f64*, A:f64*, B:f64*, NI:i64, NJ:i64, NK:i64
symbol: gemm_fp64
pyname: kernel
pyargs: alpha beta C A B
derive: NI=C.shape[0] NJ=C.shape[1] NK=A.shape[1]
outputs: C
tolerance: Every element must satisfy `|x - ref| <= a + 1e-9 * |ref|`, where `a` is at least 1e-11 and grows slightly with the length of the sums. The error of each whole output is also limited to about 1e-9 of its size. NaN and infinity must appear exactly where the reference has them.
precision: Keep every floating-point value that affects the result in Float64.
forbidden: This covers cuBLAS, its Julia wrappers and PyTorch matrix operations. Built-in matrix-multiply primitives are also excluded here, such as `tl.dot` or tensor-core instructions, so that every language has the same options.
---
Compute, for all `0 <= i < NI` and `0 <= j < NJ`:

    C[i,j] = beta * C[i,j] + alpha * sum over k of A[i,k] * B[k,j]

- `A` is NI x NK, `B` is NK x NJ and `C` is NI x NJ.
- `C` is both input and output. `A` and `B` must not change.
- The matrices are dense and have no special structure. The three sizes can differ.

**Maximum size:** NI = 8813, NJ = 9548, NK = 10283.
