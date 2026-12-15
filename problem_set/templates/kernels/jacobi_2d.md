title: a two-dimensional 5-point stencil
args: A:f64*, B:f64*, N:i64, TSTEPS:i64
tolerance: Float64 outputs must satisfy `|x - ref| <= a + 1e-9 * |ref|` for every element. Here `a` is at least 1e-11, plus a small allowance for reordered sums. NaN or infinity where the reference has none is a failure.
precision: Keep every floating-point value that affects the result in Float64.
forbidden: This covers convolution routines.
---
Repeat TSTEPS times, for all interior cells `1 <= i, j <= N-2`:

    B[i,j] = 0.2 * (A[i,j] + A[i,j-1] + A[i,j+1] + A[i+1,j] + A[i-1,j])      for every interior cell, then
    A[i,j] = 0.2 * (B[i,j] + B[i,j-1] + B[i,j+1] + B[i+1,j] + B[i-1,j])      for every interior cell

- `A` and `B` are N x N, and are equal when the call starts.
- Boundary cells of both arrays never change and must stay bit-identical.
- Both arrays are outputs. On return, `A` and `B` hold what the loop above leaves in them.

**Maximum size:** N = 11546, TSTEPS = 88. Both vary between calls.
