# Tasks

A task is one kernel to optimize. Each current task is timed on several hidden kinds of input, called regimes, chosen so that the textbook optimization wins on some and loses on others. The agent sees only `spec.md` and the starter files. Everything else in a task folder belongs to the judge or to the people who built the task.

## Which tasks are current

| Task | Status | What it is |
|---|---|---|
| `p5-mpspmv` | **current** | P5, mixed-precision matrix-vector product: a sparse matrix-vector product with per-block precision under a per-row error bound |
| `p6-deposit` | **current** | P6, charge deposition: particles add their charge to a 3D grid |
| `p7-sptrsv` | **current** | P7, sparse triangular solve: R chained solves with one sparse lower-triangular matrix |
| `p1t-grayscott2d` / `p1n-laggedxdiff` | archived | twin pair: 2D Gray-Scott, and a version with lagged cross-diffusion |
| `p3t-lorenz` / `p3n-coupledlorenz` | archived | twin pair: Lorenz ensemble, and a version with mean coupling |
| `p5t-pairfields` / `p5n-twosided` | archived | twin pair: pair fields, and a two-sided version |
| `p7t-spmv` / `p7n-satrows` | archived | twin pair: SpMV, and a version whose row sums saturate |
| `gs3d` | pilot | 3D Gray-Scott, the v1 kernel; also has GPU-language starters that are not executed |
| `spmv` | pilot | plain CSR SpMV, used by the harness tests |

**Archived** means the twin design, which was dropped (`../../CHANGES.md` §3). These tasks still work and the tests use them, so they stay here rather than in `../../archive/`. Do not build on them. Their numbering (`p1t` … `p7n`) is unrelated to the problems P1–P10.

## What a current task folder holds

```
<task>/
  task.yaml        sizes, tolerance, caps, regimes (scored_regimes), repetitions
  spec.md          the statement the agent reads; language-neutral
  oracle.py        judge-owned: draws inputs, computes the reference, checks outputs
  tracks/cpu-cpp/
    track.yaml     build command, editable and visible files, forbidden patterns
    baseline/      the starter the agent edits (kernel.cpp, kernel.h)
    judge/glue.cpp judge-owned glue between the generic buffers and the kernel
  authoring/       for people, never shown to the agent:
    card.md        the problem card: what it tests, the regimes, the design choices
    gaps.md        measured gap table: starter, recipe, shortcut, expert per regime
    expert.cpp     our reference solution
    recipe.cpp     the textbook optimization (must lose in some regime)
    shortcut.cpp   a cheap trick that must not beat the expert
    wrong/         kernels that must be rejected (cheats, races, precision errors)
    pass/ or mustpass/   correct kernels with other summation orders; must be accepted
    oracle_scalar.py     a slow, exact second oracle used to check oracle.py
```

The per-task acceptance tests are `../tests/test_task_<task>.py`. They run every kernel in `authoring/` through the real judge path, and check that each correct kernel passes and each wrong one is rejected.
