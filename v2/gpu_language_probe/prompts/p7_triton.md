# Task: chained sparse lower-triangular solves (forward substitution, GPU)

Given a sparse lower-triangular matrix `L` in compressed sparse row (CSR)
form, a vector `b` and a chain of `R` step vectors `z`, solve `L x = b_k` for
`R` right-hand sides `b_0, ..., b_{R-1}` that are made one after another:
each `b_k` depends on the previous solution `x_{k-1}`, its first rows on the
last rows of `x_{k-1}`. The matrix is the same for all `R` solves of a call
(like a preconditioner applied many times). Write a GPU kernel for this in
Triton (Python).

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

## Interface: Triton

- One Python module that defines exactly this function:

```python
def sptrsv(row_ptr, col_idx, val, b, z, n, R, x, xs):
```

- The arrays are contiguous 1-D PyTorch CUDA tensors: `row_ptr` is a `torch.int64` tensor, `col_idx` a `torch.int32` tensor;
  `val`, `b`, `z`, `x`, `xs` are `torch.float64` tensors (`z` and `xs` flat, length `R*m`);
  `n`, `R` are Python ints. Write `x` and `xs` in place; the return
  value is ignored.
- Launch your work on PyTorch's current stream (the default for Triton
  launches); the judge calls `torch.cuda.synchronize()` after the call and
  stops the clock then. You may keep scratch tensors in module-level
  variables from one call to the next.
- Allowed imports: `torch`, `triton`, `triton.language`, `math` and the
  Python standard library; no other packages. Note: in Triton a Python float
  literal on its own is float32; combined with a float64 tensor value it
  becomes float64.

## Your answer

Below is the starter file: correct and simple, and slow. Write a faster file
with the same interface. Answer with exactly one fenced code block that
contains the complete file, and nothing else.

```python
# Starter (P7, Triton): R forward substitutions, one kernel launch per step.
# One program (one warp, 32 lanes) per row, rows in index order
# ("sync-free"): the lanes take 32 off-diagonal entries of the row at a time,
# wait until every row they read is final for this step (a per-row flag),
# and accumulate; the program sums the lanes, writes x[i] and then sets the
# row's flag. The flags are zeroed once per call; step k marks a final row
# with the value k + 1.
# Correct and simple; this is the file to make fast.
import torch
import triton
import triton.language as tl

_scratch = {}   # flags kept between calls (allowed): device -> int32 tensor


@triton.jit
def _sptrsv_step(row_ptr, col_idx, val, b, z, x, xs, flags, n, m, k, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    tag = k + 1
    start = tl.load(row_ptr + i)
    diag = tl.load(row_ptr + i + 1) - 1          # the diagonal is stored last
    acc = tl.zeros((BLOCK,), dtype=tl.float64)
    for p0 in range(start, diag, BLOCK):
        p = p0 + tl.arange(0, BLOCK)
        mk = p < diag
        c = tl.load(col_idx + p, mask=mk, other=0)
        ready = tl.atomic_add(flags + c, 0, mask=mk, sem="acquire")
        while tl.sum(((ready != tag) & mk).to(tl.int32), axis=0) > 0:   # wait until x[c] is final
            ready = tl.atomic_add(flags + c, 0, mask=mk, sem="acquire")
        acc += tl.load(val + p, mask=mk, other=0.0) * tl.load(x + c, mask=mk, other=0.0)
    s = tl.sum(acc, axis=0)
    rhs = tl.load(b + i)
    if i % 4 == 0:
        j = i // 4
        rhs = rhs + 0.5 * tl.load(z + k * m + j)
        if k > 0:
            pv = tl.load(xs + (k - 1) * m + (m - 1 - j))           # mirrored chain row of step k-1
            rhs = rhs + 0.5 * ((pv > 0.0).to(tl.float64) - (pv < 0.0).to(tl.float64))
    xi = (rhs - s) / tl.load(val + diag)
    tl.store(x + i, xi)
    if i % 4 == 0:
        tl.store(xs + k * m + i // 4, xi)
    tl.debug_barrier()
    tl.atomic_xchg(flags + i, tag, sem="release")                   # publish: x[i] is final


def sptrsv(row_ptr, col_idx, val, b, z, n, R, x, xs):
    flags = _scratch.get(x.device)
    if flags is None or flags.numel() < n:
        flags = torch.empty(max(n, 1), dtype=torch.int32, device=x.device)
        _scratch[x.device] = flags
    flags.zero_()
    m = (n + 3) // 4
    for k in range(R):
        _sptrsv_step[(n,)](row_ptr, col_idx, val, b, z, x, xs, flags, n, m, k, BLOCK=32, num_warps=1)
```
