# AKOL problem set

Nine GPU kernels and 72 prompts for comparing programming languages and abstraction levels. Every kernel comes from HPCAgent-Bench, seven are also in Omokage, and every number traces to a pinned source.

**In one line:** testing is copied from HPCAgent-Bench, the rest follows Omokage without its harness, and the language comparison is AKOL's. [DESIGN.md](DESIGN.md) starts with what each paper did and what we take from it.

**Status:** proposed, 16 Dec 2026. Nothing has been run on a GPU. All nine kernels have a naive starting version in all eight tracks. They give correct results on small inputs on a CPU, with stand-ins for the GPU frameworks (Warp is the real package). Every track has a route to the copied judge ([judge/](judge)). The harness that runs agents is written and tested with a scripted agent, but its isolation needs Linux and has not run ([harness/](harness)).

| File | Content |
|---|---|
| [DESIGN.md](DESIGN.md) | Languages, abstraction levels, harnesses, time tracking, budgets |
| [PROBLEMS.md](PROBLEMS.md) | One card per kernel: sizes, results, bounds, source links, cautions |
| [../prompts/problem_set/](../prompts/problem_set) | The prompts, as `<kernel>/<track>.md` |
| `prompts.json` | Each prompt's hash, templates and source files |
| [harness/](harness) | Runs agents, records them, grades every saved version and writes the reports |
| [judge/](judge) | Connects all eight tracks to the copied judge |
| `<kernel>/<track>/` | Naive starting versions, the files agents begin from |
| `templates/starters.py` | The naive algorithms, written once; `make_starters.py` turns them into each language (`gemm` is written by hand) |
| `check_source.py` | Rejects inline PTX, SASS and other assembly, library calls for the core operation, and file access |
| [../third_party/](../third_party) | Unmodified copy of HPCAgent-Bench's judge and our nine kernels |

## Why each kernel was picked

Core six in bold. Tiers are our judgment. Omokage results are pass count out of 28 models, then median and best share of the hardware bound.

| ID | Kernel | Tier | Main technique | Why this kernel | Evidence | Chosen over |
|---|---|---|---|---|---|---|
| OH1 | **`gemm`** | easy | Tiling for data reuse | Best-known case where speed comes from reusing data in fast memory | 27/28; 89%, 6.6x | `2mm`, `3mm`, `syrk`: same technique, more code |
| OH2 | **`jacobi_2d`** | easy | Temporal blocking | Simple to get right, with a large gain for those who combine time steps | 26/28; 50%, 5.6x | `heat_3d`: AKOL already has a 3D stencil |
| OH3 | `azimint_hist` | easy | Avoiding write contention | 260 million points update 1,000 bins, so a direct port fights over memory | No published result | WarpX deposition: its Triton version is 2,058 lines |
| OH4 | **`gemver`** | medium | Fusing passes | Three steps share one large matrix, so separate kernels read it again | 27/28; 10%, 41% | `gesummv`: a single step, nothing to fuse |
| OH5 | `gramschmidt` | medium | Panel blocking | The column-by-column loop must be restructured into block updates | 23/28; 19%, 1.0x | `lu`, `cholesky`: closer to one library call |
| OH6 | **`deriche`** | medium | Parallelizing recurrences | Each value depends on the previous two, along rows and then columns | 26/28; 2%, 28% | `adi`: top scores skip the time loop mathematically |
| OH7 | **`nussinov`** | hard | Wavefront scheduling | Cells become ready along diagonals, and each needs a growing amount of work | 22/28; 5.5%, 1.3x | `seidel_2d`: lowest pass count (17), but overlaps `jacobi_2d` |
| OH8 | `trisolv` | hard | Fine-grained synchronization | Each unknown waits for all earlier ones, so launch and wait costs dominate | 24/28; 5%, 25% | `durbin`: best scores change the algorithm |
| OH9 | **`spgemm_hash`** | hard | Load balancing by row size | Rows differ in work and output size, the only sparse problem here | HPCAgent-Bench: 9/9 solved, 13x to 38x over CPU | `triangle_count`: similar, but a single output number |

**Selection rules:** only kernels from these two benchmarks, a different main technique for each, three per tier, and a Triton version of at most a few hundred lines as evidence that a higher-level version is practical.

## Prompts

| Track | Language | Level | Status | Copied judge |
|---|---|---|---|---|
| `cpp_cuda` | C++ | explicit | in the 2 Dec design | direct |
| `cpp_kokkos` | C++ | higher | proposed | wrapper |
| `julia_cuda` | Julia | explicit | exists for Gray-Scott | wrapper |
| `julia_ka` | Julia | higher | exists for Gray-Scott | wrapper |
| `python_warp` | Python | explicit | proposed | direct |
| `python_triton` | Python | higher | exists for Gray-Scott | direct |
| `rust_cuda` | Rust | explicit | in the 2 Dec design | wrapper |
| `rust_cubecl` | Rust | higher | exists for Gray-Scott | wrapper |

- **Same text in every track,** except the interface section, the track's name and the file to edit.
- **No hints.** The prompts do not name the technique, the benchmark or any published result.
- **Our wording.** The formulas were written for AKOL and checked against the pinned kernels on small inputs. Function signatures follow HPCAgent-Bench's contract.

## Where every number comes from

| Claim | Source | Copy here |
|---|---|---|
| Kernel definition, sizes, graded outputs | [HPCAgent-Bench](https://github.com/spcl/HPCAgent-Bench), commit `8cf7e4b` | Links and hashes in `problems.json` |
| HPCAgent-Bench results | `web/public/data/leaderboard.json`, same commit | `hpcagent_results.csv` |
| Omokage results | [arXiv:2611.39217v1](https://arxiv.org/abs/2611.39217v1), Figure 2 | `omokage_cells.csv` |
| Omokage operation and byte counts | Same paper, Table 2, reviewed values | `problems.json` |
| Float64 tolerance | HPCAgent-Bench, `hpcagent_bench/docs/numerical_validation.md` | `templates/kernels/` |
| Session style | Omokage, Sec. 4 and 5.1 | `templates/rules.md` |
| Grading, `score` and `submit` | HPCAgent-Bench, `docs/scoring.md` and `agent_service_contract.md` | `../third_party/`, `templates/rules.md` |
| Function signatures | HPCAgent-Bench, `abi_contract.md`, and its committed C references for seven kernels | `render_prompts.py` |
| No inline PTX or SASS | User decision, 16 Dec 2026 | `templates/rules.md`, `templates/languages/cpp_cuda.md` |
| Library and precision rules | AKOL's 2 December design, Sec. 4.4 and 4.5 | `templates/rules.md` |
| Technique per kernel | "Basis" line on each card | `problems.json` |

**Not traceable:** Omokage names no public code, so its task files and most of its problem sizes are unknown. Kernel definitions here are always HPCAgent-Bench's.

## Reading the published results

- **Omokage** divides the hardware-bound time by the measured time, on an NVIDIA B300 in Float32 (Int32 for `nussinov`). It allowed libraries, lower precision and inline PTX. Ours are Float64 on an H200 with none of these, so its percentages show relative difficulty and are not targets.
- **HPCAgent-Bench** results are C on a CPU, from three open-weight models in three setups, one run each.
- `omokage_cells.csv` leaves out the figure's marks for noted bugs and changed algorithms.

## Before the first run

1. On a Linux GPU machine, run `judge/setup.sh`. It installs the toolchains and creates the secret seeds. Commit the lock files it writes.
2. Run `harness/session.py check`. Do not run an agent on a machine where it fails.
3. Run `harness/grade.py starters`, `gemm` first. This is the first real test of the judge, the eight compilers and the signatures. `azimint_hist` and `spgemm_hash` follow the written rule and have no C reference to compare with.
4. Run one full session per agent, and compare its tokens and cost with the provider's bill.
5. Settle the items marked **[decide]** in [DESIGN.md](DESIGN.md).

## Rebuild and check

| Command | What it does |
|---|---|
| `python3 build.py --verify` | Downloads the pinned kernel files and compares hashes |
| `python3 render_prompts.py --check` | Confirms the prompts match their templates |
| `python3 check_prompts.py` | Tests the prompt formulas against the copied kernels (needs numpy) |
| `python3 judge/test_judge.py` | Tests argument passing for every kernel, and the front end (needs numpy and a C compiler) |
| `python3 harness/test_harness.py` | Runs a scripted agent through a whole session, an outage, grading and the reports (needs numpy and a C compiler) |
| `python3 make_starters.py --check` | Confirms the starting versions match `templates/starters.py` |
| `python3 test_starters.py --cubecl` | Runs all starting versions on the CPU against the prompt formulas, and type-checks the CubeCL files with the real crate. Skips tracks whose tool is missing (clang++, julia, rustc, warp-lang) |
| `python3 check_source.py --self-test` | Tests the assembly check |
| `cd ../third_party && shasum -a 256 -c SHA256SUMS` | Confirms the HPCAgent-Bench copy is unmodified |
| `python3 build.py --repo <clone> --fig2 <attainment.pdf>` | Rebuilds the data files and cards |

Edit the templates or `build.py`, not the generated files. The PDF is `figures/attainment/attainment.pdf` in the paper's arXiv source.

## Credit

- **Omokage:** Zhang, Wu, Domke, Bai, Zhuang, Wahib (RIKEN R-CCS), arXiv:2611.39217.
- **HPCAgent-Bench:** Budanaz, Paleari, Copik, et al., Hoefler (ETH Zurich), arXiv:2610.20673.
- **Original kernels:** PolyBench/C 4.2.1 (seven), pyFAI (`azimint_hist`), cuBool and nsparse (`spgemm_hash`).
