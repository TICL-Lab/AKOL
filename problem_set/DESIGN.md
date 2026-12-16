# Study design: languages, abstraction levels, native harnesses and budgets

Status: draft, 16 Dec 2026. Items marked **[decide]** are open. Nothing has been run on a GPU. [harness/](harness) implements Sections 3 to 6 and 8.

## 0. What each paper did, and what we take

**In one line:** testing is copied from HPCAgent-Bench, the rest of the study follows Omokage, and Omokage's own harness is not used.

### Omokage (Zhang et al., RIKEN, arXiv:2611.39217)

**What they did.** They gave 28 models 30 PolyBench kernels as serial C and asked for CUDA versions on a B300 GPU. Each model ran in its own coding harness, once per kernel, with no limit on turns, time or cost. They compared each solution with a hardware bound, then studied the session records to see how agents worked, cheated and failed.

| We take | Their section | Where it is used |
|---|---|---|
| Each model in its native harness, at highest effort | 5.1.3 | Section 3 |
| No session limit; the agent decides when to stop | 1, 4 | Section 4, prompts |
| One dedicated GPU, no network, profilers off | 4.3, 5.1.1 | Section 4, prompts |
| Speed as a share of the hardware bound | 3.3 | Section 8 |
| Active, model and tool time; tokens; list-price cost | 3.4 | Section 5 |
| Analysis of session records, with goals G1 to G11 | 4.5, App. A | Section 8 |
| A claimed bug counts only if a run reproduces it | 4.6 | Section 8 |
| Seven of the nine kernels, with their published results | 5.1.2, Fig. 2 | Problem set |

**We do not take:** their harness and orchestrator (no public code is named), their verifier, their Float32 setting, or their permission to use libraries, lower precision and inline PTX.

### HPCAgent-Bench (Budanaz et al., ETH Zurich, arXiv:2610.20673)

**What they did.** They built 722 kernels and a judge that grades any submitted code the same way. The judge holds secret inputs and the clock. They used it to test which changes to an agent's setup really matter, with three open-weight models, mainly on an AMD MI300A.

| We copy | Their documentation | Where it is used |
|---|---|---|
| Judge service with `score` and `submit` | `agent_service_contract.md` | Prompts |
| Secret input sizes and values, redrawn on every call | `measurement_statistics.md` | Judge |
| Correctness tolerance, held-out cases, independent re-check | `numerical_validation.md`, `scoring.md` 1.2 | Judge |
| Timing: one warmup and five timed calls on four inputs, GPU events | `scoring.md` 1.3 | Judge |
| Speedup credited only if statistically significant | `scoring.md` 1.5 | Judge |
| Anti-cheating gates | `anti_cheat.md` | Judge |
| CPU baseline: the faster of C and Numba | `scoring.md` 1.4 | Judge |
| All nine kernels and their function signatures | `abi_contract.md` | Problem set, prompts |

The code is an unmodified copy in `third_party/HPCAgent-Bench`. **We do not take** their agent driver, prompts, skill packets, token limits, or the rest of their kernels.

### What is AKOL's own

Comparing languages and abstraction levels, the ban on assembly, the budget analysis in Section 6, the technique chosen for each kernel, and the wrapper that lets their judge grade languages it does not support.

### Instructions this design follows (16 Dec 2026)

| Instruction | Where |
|---|---|
| Problems only from these two benchmarks, easy to hard, each standing for a technique | [README.md](README.md) |
| Different languages, and different abstraction levels per language | Section 2 |
| Omokage-style model plus native harness | Section 3 |
| Track time, and discuss the budget needed to reach a result | Sections 5 and 6 |
| Strictly CUDA, no inline PTX or SASS, stated in the prompt | Section 2, prompts |
| Testing copied directly from HPCAgent-Bench; the rest like Omokage, without their harness | Sections 0 and 4 |

## 1. Questions

1. Does the language change how fast a kernel an agent produces?
2. Within a language, does the abstraction level change it?
3. How much time, money and how many tokens does an agent need to reach a given result, and does that depend on language and level?

## 2. Languages and abstraction levels

Each language appears at two levels. The contrast within a row changes the abstraction and keeps the language.

| Language | Explicit GPU kernels | Higher or portable level |
|---|---|---|
| C++ | CUDA C++ | Kokkos **[decide]** |
| Julia | CUDA.jl | KernelAbstractions |
| Python | NVIDIA Warp **[decide]** | Triton |
| Rust | rust-cuda | CubeCL |

- **Explicit** means the programmer writes per-thread code for an NVIDIA GPU. **Higher** means tiles, parallel patterns or a portable kernel language.
- **No assembly in any track.** Inline PTX, SASS and LLVM IR are forbidden, and every prompt says so. They would bypass the language and level being compared. Documented CUDA C++ intrinsics, including the DPX functions, count as CUDA C++. HPCAgent-Bench has no gate for this, so `check_source.py` adds one. It must run before each grade.
- **The levels are not equal steps.** Triton works on tiles, while KernelAbstractions still works per thread. Compare levels within a language first. Pool across languages only as a secondary result.
- **Already in the repo for Gray-Scott:** CUDA.jl, KernelAbstractions, Triton and CubeCL. The repo's OpenCL track is not used here, because it is another explicit kernel language.
- **Gate:** each track must express `nussinov` and `spgemm_hash` correctly before the set is frozen. A track that cannot is replaced.

## 3. Agents: each model in its native harness

We follow Omokage (Sec. 5.1.3): each model runs in one harness, at its highest reasoning effort.

| Models | Harness |
|---|---|
| Claude | Claude Code |
| GPT | Codex |
| Gemini | Antigravity |
| Open-weight | OpenCode |

- **What a result means:** it belongs to the model and harness together, not to the model alone. Omokage states the same limit.
- **What stays clean:** the language and level comparisons, because the agent is the same on both sides.
- **Which models to run:** **[decide]**

## 4. Session

The session follows Omokage and the testing follows HPCAgent-Bench, unless marked AKOL.

- One dedicated GPU per session, no network except the judge and the model's own service, profilers off, and the same folder layout for every agent.
- No limit on turns, time or cost. The agent decides when to stop.
- The agent tests with HPCAgent-Bench's `score` and `submit`, in its unlimited mode (`multi`). `score` returns correctness and speedup on two inputs. `submit` is the real grade on four other inputs and returns only whether it is correct.
- **This differs from Omokage,** whose agents never saw the judge's result. HPCAgent-Bench found that removing `score` makes agents slower, so our results are not directly comparable with Omokage's.
- *AKOL:* one prompt per kernel, with only the interface section and file name changed per track.
- *AKOL:* the harness saves a timestamped copy of the solution file each time it changes. The agent is not told, so its behaviour is not affected.
- *AKOL:* only web tools are turned off in each agent's tool, because the session has no network.

## 5. Tracking time

| Measure | Definition | Source |
|---|---|---|
| Active time | Session time, without pauses or outages | Omokage, Sec. 3.4 |
| Model time | Waiting for the model | Omokage, Sec. 3.4 |
| Tool time | Running commands, split into compile, GPU run and other | Omokage; the split is AKOL's |
| Tokens | Uncached input, cache read, cache write, output | Omokage, Sec. 3.4 |
| Cost | Tokens at list price on a recorded date | Omokage, Sec. 3.4 |
| Best so far | Fastest correct saved version at each moment | AKOL |

After the session, the judge grades every saved version in one batch with the `submit` protocol. This gives a curve of best correct result against time, tokens and cost. The `score` answers give a rougher curve during the session.

Model time depends on provider speed and load, so report it separately. Compile time is part of a language's real cost, so keep it in active time and also show it alone.

The judge records every grade in its own database. The front end logs every `score` and `submit` with its time, build time, source and answer.

## 6. Budgets needed to reach a result

Sessions are uncapped, so budgets are read from the curves afterwards.

**Results to reach**

| Target | Meaning |
|---|---|
| First correct | First saved version that passes the judge and beats the naive version of its track |
| 90% of own best | When the agent had most of its final speed |
| Fixed fraction of the bound | Same absolute target in every track, for example 25% and 50% |
| Reference speed | Matches an expert version, where one exists |

**What to report**

| Budget | Points to read |
|---|---|
| Active time | 15 min, 30 min, 1 h, 2 h, 4 h, end |
| Cost | $1, $5, $10, $25, end |
| Tokens | Same points for each agent, set from the pilot |

- For each target: the share of sessions that reach it, and the median budget among all sessions. Sessions that never reach it count as "not reached", not as missing.
- For each budget: the attainment reached by that point, per language and level.
- Time after the last improvement: how much budget was spent with no gain.

**Limit of this method.** A curve cut at one hour shows what an uncapped agent had after an hour. An agent told it has one hour may work differently. To test this, run a small capped arm on three kernels (`jacobi_2d`, `deriche`, `spgemm_hash`) with the budget stated in the prompt. **[decide]**

## 7. Size of the study

The full grid is 9 kernels x 8 tracks = 72 cells per agent.

| Plan | Sessions per agent | Cost at $45 each | Active time at 2.1 to 5.7 h each |
|---|---|---|---|
| Core six, 1 run | 48 | about $2,100 | 101 to 274 h |
| Core six, 3 runs | 144 | about $6,400 | 302 to 821 h |
| All nine, 3 runs | 216 | about $9,600 | 454 to 1,231 h |

These are rough estimates from Omokage's four large Claude models: 75% of $7,128 over 120 sessions, and 2.1 to 5.7 hours per kernel. Other agents were much cheaper: Gemini 4 Neon averaged about $14 a session, and Codex sessions took 6 to 23 minutes. Our tasks and GPU differ, so use the pilot's numbers once they exist.

**Pilot:** `jacobi_2d`, `deriche` and `spgemm_hash`, all eight tracks, one agent, one run: 24 sessions.

## 8. Analysis

- **Main outcome:** HPCAgent-Bench's task score. Its CPU baseline is the same for every track, so the score compares languages directly.
- **Also reported:** raw GPU time, and share of the hardware bound as in Omokage. `harness/bounds.py` has the H200 bounds. Three are ours: `gemver`, `azimint_hist` and `spgemm_hash`, whose bound is loose.
- **Same timing in every track.** The judge's GPU events time them all. `judge/overhead.py` measures each track's fixed cost per call. Report it.
- **Pairing:** compare tracks within the same kernel and agent.
- **Failures:** report the pass rate beside every speed summary, so a track cannot look fast by failing the hard kernels.
- **Techniques:** label what each solution used with Omokage's goal G1 families, and compare them by language and level.
- **Session records:** analyze them with Omokage's goals G1 to G11. Count a bug only if a run reproduces it.

## 9. What this changes in the 2 December design

That design is `EXPERIMENT_DESIGN.md`, which is not on this branch.

| Topic | `EXPERIMENT_DESIGN.md` | Here | Why |
|---|---|---|---|
| Harness | mini-SWE-agent for every model | Native harness per model | User decision, 16 Dec |
| Language factor | One toolchain per language | Two abstraction levels per language | User decision, 16 Dec |
| Budget | 10 unscored and 5 scored runs | No cap; budgets read from curves | Follows from the Omokage style |
| Judge | Own `bench` service | Copy of HPCAgent-Bench's judge | User decision, 16 Dec |
| Speedup baseline | Naive version in the same language | HPCAgent-Bench's CPU baseline | Comes with their judge |
| Inline PTX and SASS | Not mentioned | Forbidden in every track | User decision, 16 Dec, for CUDA; extended to all tracks |
| Libraries and lower precision | Forbidden | Still forbidden (confirmed 16 Dec) | Omokage allows both |

The last row matters most. Forbidding libraries and lower precision keeps the languages comparable, and it means Omokage's scores on `gemm` and `gramschmidt` are not targets for us.

## 10. One judge for all languages

The test cases, hidden inputs, checks, timing and scoring are the same for every track, because the same copied judge runs them. Their judge already passes GPU arrays to a Python function and times it, which is how it grades Triton. `judge/wrap.py` uses that route for the other languages.

| Track | What happens | Copying inside the timed call |
|---|---|---|
| `cpp_cuda`, `python_triton` | Their judge grades the file directly | none |
| `python_warp` | Graded directly as Python on the GPU | none |
| `cpp_kokkos`, `rust_cuda` | Built as a library; a generated Python function passes it the same GPU pointers | none |
| `julia_cuda`, `julia_ka` | Loaded into Julia inside the judge's process, which wraps the same GPU pointers | none |
| `rust_cubecl` | As for Rust, with a small patch so that CubeCL can use memory it did not allocate | none |

**What differs between tracks**

- **Call cost:** wrapped tracks pay for one Python-to-native call, and CubeCL also waits for its own queue. This should matter only for very short kernels, but it must be measured.
- **Library check:** the judge inspects CUDA libraries for clocks and sleeps, and we run the same check on Kokkos libraries. Rust cannot pass it, because Rust's standard library imports some of those functions. For Rust and Julia, `check_source.py` bans them in the source. That is a text check which a determined agent could evade, so read the top solutions by hand.
- **Memory checker:** the judge's sanitizer step covers CUDA and not the wrapped tracks.
- **Slow calls:** the judge normally stops calls after 1 s or twice the baseline time. Julia could use that up just starting and compiling, so every track gets at least 20 s.
- **Scratch memory:** their judge can give CUDA untimed scratch memory. We turn this off, because the other tracks cannot have it.

**Still open**

| Item | Detail |
|---|---|
| GPU test | No track has been built or graded on a GPU. Start with the `gemm` starting versions |
| Starting versions | Same algorithm in every track, so no language starts ahead. `test_starters.py` checked the results on a CPU with small inputs. The CubeCL files, our wrapper and the patch also type-check against the real CubeCL crate with its CUDA backend. Real GPU compilers, full sizes and speed are untested |
| Agent isolation | Written (`harness/isolate.py`) but never run, because it needs Linux. `harness/session.py check` tests it |
| Agent records | Only the Claude reader was checked against a full real session. See the table in `harness/README.md` |
| `trisolv` shortcut | The benchmark's inputs let an iterative method converge in 10 passes over the matrix, at every size tried (500 to 6,000). Ten passes cost at least ten times the bound, so this can reach at most 10% of it. Omokage's median was 5% and its best 25%. The method is allowed by our rules: label it when it appears **[decide]** |
| Reference speed | The benchmark's Triton versions use another calling convention, so no expert version is graded yet |
| Seeds | `setup.sh` creates them. Keep a private copy, because results from different seeds are not the same test |
| Version locks | CubeCL's lock file is committed, because a newer `llvm-sys` release (231.0.6) breaks CubeCL 0.11.4. `setup.sh` creates the `rust_cuda` lock and the Julia manifest on its first run. Commit them, and record the Triton version, before the study |
| Platform | Their judge needs Linux and DaCe, and has not been run by us |
| rust-cuda | Needs LLVM 7 and a fixed nightly compiler. It is the likeliest track to need more work |
| Other kernels | Only our nine were copied. Code that lists the full set may need a check |
| License | The copy is GPL-3.0-or-later. Sharing AKOL with it inside means meeting that license's terms. The user accepts this for testing (16 Dec). AKOL has no license file yet, so settle it before sharing the repo |
