# Task: cloud-in-cell charge deposition on a periodic 3D mesh (GPU)

Particles carry signed charge. Spread each particle's charge over the eight
mesh cells around it with trilinear (cloud-in-cell) weights, and add up
everything that lands in each cell. One evaluation; there are no time steps.
Write a GPU kernel for this in {language}.

## Data

All arrays are 1-D, contiguous, and already in GPU memory.

- `nx`, `ny`, `nz`: mesh extents (integers, each at least 2). The mesh is
  periodic in all three directions. Cell `(ix, iy, iz)` has the linear index
  `ix + nx*(iy + ny*iz)` (0-based).
- `npart`: number of particles (at least 1).
- `cell`: `npart` int32 values, each particle's base cell as a 0-based linear
  index in `[0, nx*ny*nz)`.
- `fx`, `fy`, `fz`: `npart` float64 values in `[0, 1)`, the particle's
  position inside its base cell along x, y and z.
- `q`: `npart` float64 values, the charges, of either sign, `|q| <= 3`.
- All inputs are read-only. Output: `rho`, `nx*ny*nz` float64 values,
  indexed like the cells. The contents of `rho` on entry are unspecified
  (the judge may fill it with anything, and does not keep your previous
  answer in it); every cell must be written.

## The computation

Two statements; together they define the whole array `rho`:

1. Every cell of `rho` starts at zero.
2. For every particle `p` with base cell `(ix, iy, iz)`: for each of the eight
   corners `(dx, dy, dz)` with `dx, dy, dz` in `{0, 1}`, add
   `q[p] * wx * wy * wz` to the cell `((ix+dx) mod nx, (iy+dy) mod ny, (iz+dz) mod nz)`,
   where `wx = fx[p]` if `dx = 1` and `wx = 1 - fx[p]` if `dx = 0`
   (likewise `wy` with `fy`, `dy` and `wz` with `fz`, `dz`).

The additions in a cell may be done in any order, and the four factors of
each product `q[p] * wx * wy * wz` may be multiplied in any order. Only
these reorderings are guaranteed to pass the tolerance below. Other
rewritings change the rounding and may fail it in crowded cells: for
example, accumulating per-cell sums such as `sum q`, `sum q*fx`, ...,
`sum q*fx*fy*fz` and expanding the eight corners from them afterwards
(its error grows with the sum of the charges of a cell, not with the
additions the cell receives).

## Requirements

- Precision: float64 throughout. Each cell `c` must be within
  `2e-14 + (m_c + 16) * 2^-52 * S_c` of the exact sum of its additions, where
  `m_c` is the number of additions the cell receives and `S_c` the sum of
  their absolute values. This allows float64 additions in any order. Some inputs
  are built so that every product and every partial sum is exact in float64
  in any order (fractions that are multiples of 1/8, integer charges); on
  those inputs every cell must match the reference exactly, so there any
  missed or duplicated addition fails, and two runs on the same inputs must
  give the same bits. (On other inputs, a missed addition far smaller than
  a cell's rounding budget can go unnoticed; it is still wrong.)
- Sizes: `nx`, `ny`, `nz` from 2 up to 192 (not necessarily equal, often odd
  or prime); `npart` from 1 up to 4,194,304. A cell may receive up to
  131,072 additions.
- Inputs vary from call to call, in size and in distribution: particles may
  be spread evenly over the mesh or crowded into clouds of any size, they may
  come in any order (including already ordered by cell), and many may share
  a cell. The sizes and distributions used for testing and timing are not
  disclosed.
- The whole call is timed, including zeroing the mesh and any sorting,
  binning or scratch memory your code uses. Memory (buffers, work arrays)
  may be kept from one call to the next; results, or anything computed from
  one call's inputs (sorted orders, lists of touched cells, partial meshes),
  may not: each call must compute its answer from the inputs of that call.
  The judge gives different inputs to every call, including calls of the
  same size.
