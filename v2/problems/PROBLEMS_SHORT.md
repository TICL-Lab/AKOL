# AKOL problems in two sentences each

The set: `PROBLEM_SET.md` §3. Full cards: `proposals/`, linked per problem from `README.md`. Level L1 is easiest, L4 hardest. Q1 = precision under an error bound, Q2 = small and irregular shapes, Q3 = races and rounding errors that tests miss.

**P1. Gray-Scott 3D (L1, built earlier).** Two coupled fields evolve on a 3D grid by a reaction-diffusion stencil. The work is fusing passes and tiling for cache; it anchors the easy end of the scale.

**P2. Sparse matrix-vector product, uniform rows (L1).** A standard CSR product where every row has about the same length. There is little left to gain, so it tests whether agents stop when nothing is left.

**P3. Staggered acoustic wave stencil (L2, provisional).** Pressure and velocity fields on offset grids advance by an 8th-order leapfrog in a variable medium. Fusing time steps is fiddly because the fields need each other's neighbours, so the halo grows with every fused step.

**P4. Many small Cholesky factorizations (L2, Q2).** Thousands of packed matrices of mixed sizes (4 to 64) must each be factorized. The hard part is mapping uneven sizes to threads: a large tile spills registers, while one thread per matrix leaves most of the hardware idle.

**P5. Mixed-precision sparse matrix-vector product (L2, Q1). Built, screened.** Each block of the matrix may be stored in a cheaper format (int8, int16, float32) or dropped, as long as every row's error stays under a given bound. The agent must choose the precision per block, and must notice when compressing does not pay at all (one product, or blocks that need float64).

**P6. Charge deposition (L3, Q3, Q2). Built, screened.** Millions of particles add charge to the 8 surrounding cells of a 3D grid, with inputs that range from uniform to tightly clustered. Hot cells cause contention and races, and sorting the particles first helps on clustered inputs but is wasted work on sorted or diffuse ones.

**P7. Sparse triangular solve (L3, Q2, Q3). Built, screened.** A chain of solves with the same sparse lower-triangular matrix, whose dependency structure ranges from a few wide levels to long thin chains. Analysing the dependencies once pays off for shallow, wide structures over many solves, and loses on deep chains or a single solve.

**P8. Short-range particle forces (L3, Q2, Q3).** Particles interact with neighbours within a cutoff, using given cell lists over a clustered density. The difficulty is ragged gathers and load balance, and deciding whether to compute each pair once or twice.

**P9. Tile low-rank product with per-tile precision (L4 flagship, Q1, Q2).** A large matrix stored as low-rank tiles multiplies a block of vectors, with each tile's precision chosen under one global error bound. It combines uneven tiles, several number formats in one kernel and unpacking low-bit data in fast memory; it needs a GPU and about 2-3 weeks to build.

**P10. Banded integer alignment (L3, optional, Q2, Q3).** Many sequence pairs of ragged lengths are aligned by a banded dynamic program with an exact integer result. The work is holding the wavefront in registers and keeping the lanes busy when lengths differ.
