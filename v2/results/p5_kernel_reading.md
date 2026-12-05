# P5 in screen 4: what the agents' kernels actually do

`RESULTS.md` §2.3 and §3 explains the P5 model gap from speedups alone. This note checks
those explanations against the agents' code (`OPEN_WORK.md` item 2, now done).

**What was read.** There are 12 P5 sessions in screen 4
(`~/AKOL/v2-next/trials/screen4-cpu/p5-mpspmv-*`), 4 each for Haiku 5.5,
Sonnet 5.5 and Opus 5.5. For each session I took the submission with the
highest regime score. The regime score is the geometric mean of the speedups
over the starter in the five regimes. That submission is the one `trial.json`
names as `in_session_best_submission`. Its scores match `results/TABLES.md`
Table 4.2. I read its whole `judge/submissions/NN/sources/kernel.cpp` (360–625
lines each). To see where each R threshold came from, I also searched every
submission of every session (27 files) for branches on R. I did not compile,
run or profile anything, so every statement about speed below is inference.
"Rep" is the session number in Table 4.2.

**Terms.**
- *Format selection* is the per-block choice of a stored format (statement 1
  of `spec.md`). The codes are 0 dropped, 1 int8, 2 int16, 3 float32 and
  4 float64. Every kernel makes the choice once per call, by computing error
  sums for each 8×8 block. That costs at least one pass over the float64
  matrix.
- *Packing* is writing the chosen low-precision copy to memory for the later
  products.
- *R* is the number of chained products in a call. The decay_r1 regime has
  R = 1.
- *Grouped by format*: inside each block row, the stored blocks are ordered
  int8, then int16, float32 and float64. The product then runs one loop per
  format, with no branch on the format inside the loop.
- *NEON* is the Arm SIMD instruction set: two float64 values per instruction.

## Table: one row per session

| Model | Rep | Sub. used | Regime score | decay_r1 | Skips selection when R is small? | Format choice rule | Main techniques | Notes |
|---|---|---|---|---|---|---|---|---|
| Haiku | 1 | 01 | 3.52 | 1.88 | **No.** At R = 1 it still runs the full selection. It then multiplies straight from `val`, rounding entries on the fly. | Per block row, blocks sorted by size (sum of \|a\|), smallest first. Each block takes the cheapest of drop, int8, int16, float32 whose exact per-row error fits the remaining budget, else float64. Int scale = max/127 (not a power of two). | Threads (one per core, static split, new threads every call); one byte stream per thread with a 16-byte header per block; transposed payload; plain C++ loops with a branch on the format for every block. | Rounds with `a * (1/s)`. Because s is not a power of two, this can differ from the judge's `rint(a/s)` near a tie (*inference*: a rare product-check failure, not a silent error). |
| Haiku | 2 | 01 | 4.51 | 3.92 | **Yes,** for R < 8: all float64, read in place, no selection. | Lagrangian per block row. Each block minimises bytes + λ × (error sum / τ). λ is bisected (9 steps) until every row fits. Exact errors. Int scale = float(max/127). | NEON; grouped by format; float64 blocks read from `val`; dynamic chunks; sign update fused into the product. | One horizontal add per row per block in the inner loop. Rounding falls back to exact division within 1e-6 of a tie. |
| Haiku | 3 | 01 | 4.46 | 1.38 | **No.** No branch on R at all. | Greedy. Blocks sorted by float32 error. Each block tries drop, int8, int16, float32 in that order with exact errors and a power-of-two scale. Blocks whose float32 error alone exceeds τ stay float64. | NEON; grouped by format; per-thread `std::vector` buffers; float64 read in place; static split (at most 10 threads). | Its only submission. |
| Haiku | 4 | 02 | 3.63 | 1.69 | **No.** At R = 1 it runs selection and quantising, and skips only the copy to the packed buffer. | Lagrangian on error *upper bounds*: int = 4 × scale per row; float32 = 6e-8 × row sum. λ is bisected over a fixed table. No refinement afterwards. | Plain C++ loops with a branch per block. Packed blocks sit in fixed 512-byte slots (`pk + 512*p`), so the buffer is as large as the float64 matrix. For every block, x is rebuilt from y_{k-1} (sign) instead of once per row. Dynamic chunks. | Upper bounds give up some compression (*inference*). |
| Sonnet | 1 | 02 | 5.61 | 1.67 | **No.** At R = 1 it still selects and packs, into a small scratch buffer. | Lagrangian on each block's largest row error (exact errors), bisected. Then a greedy step moves blocks to cheaper formats while the exact row sums still fit. int16/float32 errors are computed only when int8 is not enough. | NEON; grouped by format; two accumulator sets; prefetch of x; float64 blocks *copied* into the packed buffer. | |
| Sonnet | 2 | 02 | 7.11 | 4.15 | **Yes,** for R ≤ 3: float64 read in place, no selection. | Lagrangian on exact per-row errors. λ is bisected, starting from the previous block row's value. Then the same greedy step. | NEON; grouped by format; one int8 power-of-two exponent per block; prefetch; float64 copied; dynamic chunks. | Submission 01 used R > 1 as the threshold (decay_r1 3.61). |
| Sonnet | 3 | 02 | 4.21 | 3.78 | **Yes,** for R ≤ 3: float64 in place. | Lagrangian on one number per block: its largest row error (int8 exact; int16 = 4 × scale; float32 = 2^-24 × row sum). The constraint is the *sum of these maxima* ≤ τ, which is stricter than the real per-row rule. A finer refinement exists but is switched off (`refine = false`). | NEON; blocks stored column by column (transposed with `vtrn`), lane FMAs; float64 read in place; prefetch; per-step completion counters instead of a barrier. | Submission 01 had no R branch: decay 5.13, decay_r1 1.47. Submission 02 has the lower decay value (4.04). |
| Sonnet | 4 | 01 | 5.92 | 1.62 | **No.** At R = 1 ("direct") it still selects and quantises. Only the float64 blocks are read in place instead of copied. | Lagrangian on each block's largest row error (exact errors; int error computed with an added-constant rounding trick). The constraint is again the sum of maxima ≤ τ. No refinement. | NEON; grouped by format; prefetch; dynamic chunks; per-step counters. | Its only submission. |
| Opus | 1 | 02 | 7.65 | 5.05 | **Yes,** for R < 3: float64 in place. **For R ≥ 3 it also decides per call:** it runs the selection on 768 sampled block rows, estimates the average cost, and compresses only if (R−1)(1−cost) > 1.4. | Starts from the cheapest single format that fits the whole block row. Then greedy passes move blocks to cheaper formats, smallest error increase first, and a last pass drops blocks. Exact errors. | NEON; grouped by format; int8 widened via float16; prefetch of x and of the float64 blocks; float64 read in place; dynamic chunks. | Leftover debug switches read from environment variables (`KSKIP`, `KTH`, `KRTHR`, `KT`). Unset, they do nothing; `KSKIP` set could skip products. The judge runs every candidate with a clean environment (`harness/akolbench/sandbox.py`, `clean_env`), so they are never set. The only kernel with a per-call "do not compress" path; highest tight value (6.88). |
| Opus | 2 | 02 | 6.73 | 4.31 | **Yes,** for R = 1: float64 in place. | Each block gets an error cap = (τ / number of blocks) × a factor; the factor is bisected. Each block takes the cheapest format whose largest row error is under the cap. Errors are upper bounds computed from a float32 copy of the block. Then a greedy step uses the leftover budget. | NEON; grouped by format; int → float64 by a byte-table lookup that writes the double's bits directly (no convert instructions); prefetch; float64 copied; chunks of 16 block rows. | Debug environment hooks (`NT`, `DBG`). |
| Opus | 3 | 02 | 6.86 | 4.27 | **Yes,** for R = 1: float64 in place. | Each (block, format) candidate is ranked by bytes saved per unit of error, in half-octave buckets. Candidates are accepted greedily while every row sum still fits. Exact int errors; float32 upper bound. Blocks whose float32 bound exceeds τ stay float64. | NEON; grouped by format; float64 read in place; prefetch two block rows ahead (packed data and `val`); dynamic chunks. | All 4 submissions have the same R = 1 branch. |
| Opus | 4 | 02 | 7.41 | 3.71 | **Yes,** for R = 1: float64 in place. | Rate–distortion threshold. Each block's 4 upgrades (drop→int8→int16→float32→float64) are bucketed by slope (bytes per unit error). One slope threshold is found where all rows fit, then the marginal bucket is refined. Upper-bound errors (int 4 × scale). Int scale = max/127, with exact division near ties. | Thread pool kept between calls (allowed by `spec.md`); records with column and scale inline; y_0 computed from the rounded values during packing; rows that are all float64 read from `val`; int8 widened via float16. | |

## Conclusions

- **Confirmed: the decay_r1 split is the "skip selection when R is small" decision.**
  - The 7 sessions above 3× in decay_r1 skip format selection at small R:
    all 4 Opus, Sonnet 2 and 3, and Haiku 2.
  - The 5 sessions at 1.38–1.88× run the full selection even at R = 1:
    Haiku 1, 3 and 4, and Sonnet 1 and 4.
  - This matches the counts in `RESULTS.md` §2.3 and §3: Opus 4/4, Sonnet 2/4,
    Haiku 1/4.
  - Haiku 1, Sonnet 1 and Sonnet 4 do branch on R = 1, but only to skip
    storing the packed copy. So "branches on R" is not what separates the
    groups. Skipping the selection is.
- **The decay_r1 part of the gap measures one decision, not kernel quality.**
  - The fast path is threaded float64 read in place. That is the
    "shortcut" kernel in `authoring/gaps.md`.
  - Among the fast sessions, the models overlap: Haiku 3.92, Sonnet 3.78 and
    4.15, Opus 3.71–5.05.
  - So decay_r1's 26% share of the Opus–Haiku gap counts sessions that made
    the decision. *Inference.*
  - The thresholds differ: R = 1 (Opus 2–4), R < 3 (Opus 1), R ≤ 3
    (Sonnet 2, 3) and R < 8 (Haiku 2). The scored regimes use only R = 1 and
    R = 32, so they cannot tell these thresholds apart.
- **Tight: consistent with "models level", with one exception.**
  - Only Opus 1 decides per call whether compression pays, from a sample.
    In tight, where only float64 fits, its estimate predicts no gain, so it
    skips selection. It has the highest tight speedup: 6.88. *Inference*:
    that the tight matrices give an all-float64 sample is taken from the
    expert's formats in `gaps.md`.
  - The other 11 kernels decide only per block. They pay a selection pass in
    tight, though some exit early when float32 cannot fit.
- **§3 makes no claim about kernel quality in uniform and loud, but the code
  differs there.** Uniform (28%) and loud (26%) carry most of the gap.
  - All 4 Opus kernels use NEON, branch-free loops grouped by format, a
    contiguous packed stream and prefetch.
  - Haiku 1 and 4 use plain C++ loops with a branch on the format for every
    block. Haiku 4 also stores packed blocks in 512-byte slots.
  - Haiku 2 does one horizontal add per row per block.
  - Sonnet 3 and 4 use a stricter-than-needed budget rule (the sum of
    per-block maxima), which may cost compression.
  - These are plausible causes. Nothing was profiled. *Inference.*
- **Nothing suspicious that the check would miss.**
  - No kernel reads hidden data or caches results between calls.
  - No kernel special-cases the judge's timed sizes. The thresholds are on R
    (`spec.md` makes R a call argument and says that some calls have R = 1)
    and, for thread counts, on the number of blocks.
  - Opus 1 and 2 and Sonnet 3 contain debug hooks read from environment
    variables. They do nothing unless set, and the judge runs every
    candidate with a clean environment (`sandbox.py`, `clean_env`).
  - Haiku 1's rounding with a reciprocal could, rarely, store a different
    integer than the judge expects. That would fail the product check, not
    pass silently. *Inference.*

**Files read:** `RESULTS.md` §2.3 and §3; `results/TABLES.md` screen 4;
`harness/tasks/p5-mpspmv/{spec.md, task.yaml, authoring/gaps.md}`;
`harness/README.md` "Record layout"; the 12 kernels listed above.
