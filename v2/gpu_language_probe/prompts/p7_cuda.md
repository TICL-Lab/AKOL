# Task: chained sparse lower-triangular solves (forward substitution, GPU)

Given a sparse lower-triangular matrix `L` in compressed sparse row (CSR)
form, a vector `b` and a chain of `R` step vectors `z`, solve `L x = b_k` for
`R` right-hand sides `b_0, ..., b_{R-1}` that are made one after another:
each `b_k` depends on the previous solution `x_{k-1}`, its first rows on the
last rows of `x_{k-1}`. The matrix is the same for all `R` solves of a call
(like a preconditioner applied many times). Write a GPU kernel for this in
CUDA C++.

## Data

All arrays are 1-D, contiguous, and already in GPU memory.

- `n`: number of rows and columns (integer). `nnz`: number of stored
  entries (`nnz = row_ptr[n]`). `R`: number of solves in the call.
  `m = (n + 3) / 4` (integer division): the number of chain rows, the rows
  `i = 4 j` for `0 <= j < m`.
- `row_ptr`: `n + 1` int64 values, increasing, `row_ptr[0] = 0`,
  `row_ptr[n] = nnz`. Row `i` owns the stored entries
  `row_ptr[i] <= p < row_ptr[i+1]`; every row has at least one (its
  diagonal). Row, column and entry indices are 0-based.
- `col_idx`: `nnz` int32 column indices. Within a row they are strictly
  increasing, and the last stored entry of row `i` is the diagonal
  (`col_idx[row_ptr[i+1] - 1] = i`). All other entries of row `i` have
  columns `j < i`. A row may have no entry besides its diagonal.
- `val`: `nnz` float64 values. `b`: `n` float64 values.
- `z`: `R * m` float64 values in [-1, 1]; step `k` is `z[k*m .. k*m+m-1]`.
- All inputs are read-only. Outputs: `x` (`n` float64 values, the solution
  of the last step `x_{R-1}`) and `xs` (`R * m` float64 values, laid out like
  `z`: `xs[k*m + j] = x_k[4 j]`, the chain rows of every step, the last step
  included). The contents of the outputs on entry are unspecified (the judge
  may fill them with anything); every value must be written.

## The computation

For `k = 0, 1, ..., R - 1`, in this order:

1. The right-hand side `b_k`: `b_k[i] = b[i]` for every row that is not a
   chain row, and for the chain rows `i = 4 j`:
   `b_k[i] = (b[i] + 0.5 * z[k*m + j]) + 0.5 * sign(x_{k-1}[4 (m-1-j)])`,
   added in that order. Note the mirrored row: chain row `j` uses the
   previous step's chain row `m-1-j` (`xs[(k-1)*m + m-1-j]`), so the first
   rows of `b_k` need the last chain rows of `x_{k-1}`. `sign` is +1 for a
   positive value, -1 for a negative value and 0 for zero (either sign of
   zero), and the last term is left out for `k = 0`. The sign is that of the
   value you write to `xs` for step `k - 1`; the judge rebuilds `b_k` from
   your own `xs`, so near-zero values cannot make a correct kernel fail.
2. The solve: for every row `i`, in an order where each `x_k[j]` with `j` in
   row `i` is already final: `x_k[i] = (b_k[i] - sum over the off-diagonal entries p of row i of val[p] * x_k[col_idx[p]]) / val[diag_i]`,
   where `diag_i = row_ptr[i+1] - 1`.
3. Write `xs[k*m + j] = x_k[4 j]` for every `j`; after the last step write
   `x = x_{R-1}`.

Row `i` therefore depends on every row `j` it stores; the rows that can be
computed at the same time form "levels" (rows whose dependencies are all in
earlier levels). Any order or schedule that respects the dependencies, and
any order of summation inside a row, is allowed, and only these are
guaranteed to pass: the tolerance below leaves ample room for rounding in
any such order. Other algorithms (iterations, approximate or explicit
inverses of blocks, truncations) are not guaranteed to pass, because
`|L^-1|` can be large on these inputs. The solves of one call use the same
`L`, so anything computed from `L` (levels, orderings, schedules) may be
computed once per call and used by all `R` solves.

## How correctness is judged

For every step `k`, the judge rebuilds `b_k` from your `xs` of step `k - 1`
(statement 1) and solves `L x_k = b_k` in float64. Your `xs` of step `k`,
and at the last step your whole `x`, must match that solution within
`|x - x_ref| <= 1e-9 + 1e-9 * |x_ref|` per value. No NaN or Inf.

## Requirements

- Precision: float64 throughout.
- Sizes: `n` from 1 up to 4,000,000; on average up to 16 stored entries per
  row; a single row can hold up to 20,000 entries; `R` from 1 up to 64. The
  sizes used for testing and timing are not disclosed and change from call
  to call. Most timed calls use a chain of a few tens of solves, some a
  single solve (`R = 1`).
- The matrix, not only `b` and `z`, changes on every call, and so does its
  dependency structure (`row_ptr` and `col_idx` included), even between
  calls of the same size. Across calls the structure varies widely: the
  longest dependency chain ranges from a handful of rows to a large
  fraction of `n`, levels range from a few rows to a large fraction of `n`,
  row lengths vary irregularly, and some rows may be read by very many
  others. Any analysis of the matrix (levels, orderings, schedules) must be
  done inside the call and is part of the timed work.
- Memory (buffers, work arrays) may be kept from one call to the next;
  results, or anything computed from one call's inputs (levels, orderings,
  schedules, solutions), may not: each call must compute its answer from
  the inputs of that call. The judge gives different inputs to every call,
  including calls of the same size.
- Input ranges: diagonal values in [0.5, 2]; off-diagonal values negative,
  and in every row with off-diagonal entries their absolute values add up
  to the diagonal value (L is not strictly diagonally dominant). `b` is
  either uniform in [-1, 1] or mostly zero with sparse entries of size up
  to 1000. The exact solution is well conditioned for forward
  substitution: a correct float64 solve in any summation order stays well
  inside the tolerance (under a fifth of it on the deepest inputs).
- Timing: each call is timed as a whole, including any analysis of the
  matrix and all `R` solves.

## Device, checking and timing

- One NVIDIA T4 GPU (Turing, compute capability 7.5 / sm_75, 40 SMs, 16 GB,
  4 MB L2 cache). Float64 arithmetic runs at 1/32 of the float32 rate;
  float64 `atomicAdd` is supported in hardware. Toolchain: CUDA 12.6
  (nvcc 12.6.85), Python 3.10 with PyTorch 2.14.1 (cu126) and Triton 3.8.0,
  Julia 1.13.4 with CUDA.jl 6.5.1.
- Your file is checked against a float64 reference with the rule above on
  many inputs, and timed against the starter file below (same language) on
  5 hidden input regimes (the same function, different sizes or
  distributions; which ones is not disclosed). A file is correct only if it
  is correct on every input. Its score is the geometric mean over the
  regimes of its speedup over the starter (starter time / your time). Each
  call is timed as a whole: wall clock from the call until all GPU work it
  started has finished. Timed calls come after untimed correctness calls in
  the same process, so compilation at the first call (Triton, CUDA.jl) is
  not timed.
- All work runs on the GPU. Host code may allocate memory, launch kernels
  and read back a few scalars, but the computation itself must not be done
  on the CPU. The solves (statement 2) must be done by kernels you write in the target
  language; library routines of the allowed list may be used for other steps
  (zeroing, sorting, prefix sums, level analysis).
- One file, one answer: you get no feedback and no second attempt. Do not
  print anything.

## Interface: CUDA C++

- One `.cu` file that defines exactly this function (the judge uses this
  declaration):

```cuda
#include <cstdint>
extern "C" void sptrsv(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                       const double* b, const double* z, long long n, long long R,
                       double* x, double* xs);
```

- Built with `nvcc -O3 -arch=sm_75 -std=c++17 -shared -Xcompiler -fPIC -o kernel.so kernel.cu`
  and called from Python through `ctypes`; every pointer is a device pointer
  (from a contiguous PyTorch CUDA tensor), `row_ptr` is int64, `col_idx` is int32, `val`, `b`, `z`, `x`, `xs` are float64; `n`, `R`
  are passed by value. Write `x` and `xs` in place.
- Launch your work on the default stream (stream 0), or synchronize before
  returning; the judge synchronizes the device after the call and stops the
  clock then. You may keep scratch memory (for example `cudaMalloc` into a
  `static` pointer) from one call to the next.
- Allowed: the CUDA runtime API and the headers that ship with the CUDA 12.6
  toolkit (including CUB, Thrust and cooperative groups); no other libraries.

## Your answer

Below is the starter file: correct and simple, and slow. Write a faster file
with the same interface. Answer with exactly one fenced code block that
contains the complete file, and nothing else.

```cuda
// Starter (P7, CUDA C++): R forward substitutions, one kernel launch per
// step. One warp per row, rows in index order ("sync-free"): each lane takes
// every 32nd off-diagonal entry of the row, waits until the row it reads is
// final for this step (a per-row flag), and accumulates; the warp sums the
// lanes, lane 0 writes x[i] and then sets the row's flag. The flags are
// zeroed once per call; step k marks a final row with the value k + 1.
// Correct and simple; this is the file to make fast.
#include <cstdint>
#include <cuda_runtime.h>

static int* g_flags = nullptr;      // scratch kept between calls (allowed)
static long long g_cap = 0;

__global__ void sptrsv_step(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                            const double* b, const double* z, double* x, double* xs, int* flags,
                            long long n, long long m, int k) {
    const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;  // this warp's row
    const int lane = threadIdx.x % 32;
    if (i >= n) return;                       // whole warps leave together
    const int tag = k + 1;
    const int64_t start = row_ptr[i], diag = row_ptr[i + 1] - 1;   // diagonal stored last
    double s = 0.0;
    for (int64_t p = start + lane; p < diag; p += 32) {
        const int c = col_idx[p];
        while (atomicAdd(&flags[c], 0) != tag) { }   // wait until x[c] is final for step k
        __threadfence();
        s += val[p] * x[c];
    }
    for (int off = 16; off > 0; off /= 2) s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane == 0) {
        double rhs = b[i];
        if (i % 4 == 0) {
            const long long j = i / 4;
            rhs += 0.5 * z[k * m + j];
            if (k > 0) {
                const double pv = xs[(k - 1) * m + (m - 1 - j)];   // mirrored chain row of step k-1
                rhs += 0.5 * (double)((pv > 0.0) - (pv < 0.0));
            }
        }
        const double xi = (rhs - s) / val[diag];
        x[i] = xi;
        if (i % 4 == 0) xs[k * m + i / 4] = xi;
        __threadfence();
        atomicExch(&flags[i], tag);           // publish: x[i] is final for step k
    }
}

extern "C" void sptrsv(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
                       const double* b, const double* z, long long n, long long R,
                       double* x, double* xs) {
    if (n > g_cap) {
        if (g_flags) cudaFree(g_flags);
        cudaMalloc(&g_flags, n * sizeof(int));
        g_cap = n;
    }
    cudaMemsetAsync(g_flags, 0, n * sizeof(int));
    const long long m = (n + 3) / 4;
    const int threads = 128;                  // 4 rows per block
    const long long blocks = (n * 32 + threads - 1) / threads;
    for (int k = 0; k < (int)R; ++k)
        sptrsv_step<<<(unsigned)blocks, threads>>>(row_ptr, col_idx, val, b, z, x, xs, g_flags, n, m, k);
}
```
