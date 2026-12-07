# AKOL v2

**The question.** Can AI coding agents make high-performance computing (HPC) kernels faster? And does the programming language they write in matter? The language question needs GPUs. Every agent run so far is on CPU, in C++. A small one-shot probe on one GPU gave a first, weak look at the language question ([`gpu_language_probe/FINDINGS.md`](gpu_language_probe/FINDINGS.md)).

**How we test it.** An agent gets a slow but correct kernel and a fixed number of steps to speed it up. A hidden judge checks every version for correctness and times it. Each task is timed on several hidden kinds of input: the well-known optimization wins on some and loses on others. So the agent has to look at its data and decide.

This folder is the second version of the study. The first, v1 (agents optimizing a Gray-Scott reaction-diffusion kernel), is in the repository root and is unchanged.

## Where things stand (5 Dec 2026)

| | |
|---|---|
| **Built** | The harness (judge, sandbox, agent runner), tested and reviewed. Three of the ten planned problems, for CPU in C++: P5 (mixed-precision matrix-vector product), P6 (charge deposition) and P7 (sparse triangular solve). |
| **Run** | 75 short screening sessions with Claude Haiku 5.5, Sonnet 5.5 and Opus 5.5, on one laptop, with three sessions running at once. |
| **Found** (working hypotheses, not confirmed) | 1. **Routine work is largely solved.** All three models usually end with correct, faster kernels and apply the standard optimizations. 2. **The models differ in judgment, and in code quality.** One visible difference is whether a kernel checks that an optimization pays off for the input at hand: in one kind of input of P5 (matrix-vector product), 4 of 4 Opus kernels made this check, against 2 of 4 Sonnet and 1 of 4 Haiku (12 sessions, one task). That decision explains about a quarter of the Opus–Haiku gap on P5; most of the rest goes with visibly tighter vector code. 3. **No model handled long dependency chains well.** On P7 (triangular solve), on the inputs where rows must be solved in a long strict order, the models mostly stayed near the starter's speed (14 of 24 values within 0.9–1.3×). 4. **Part of the result may come from memory.** In one call with no tools, the smaller models already got much of their full result on P5. |
| **How firm** | At most 4 sessions per model and task. The sharpest model comparisons: on P5 (matrix-vector product), Opus scored above Haiku in every screen that ran it, and in the last screen all four Opus sessions beat all four Haiku sessions (p = 0.029, the smallest value possible with 4 against 4). On P7 (triangular solve), Haiku scored below the other two in the last screen. On P6 (charge deposition) there was no clear order. The design's pre-specified test (tasks as blocks, Holm correction) cannot reach significance within one screen. Pooled over all screens it puts Haiku below Opus (Holm p = 0.012), but the pooled blocks reuse the same tasks. Details in `RESULTS.md`. |
| **P5 and recall** | P5 (matrix-vector product) fails one of its own acceptance gates: with one call and no tools, Sonnet already gets about 0.7 of the expert's gain in one kind of input. PI decision (5 Dec): P5 stays, labelled "fails S3", with each model's recall score shown beside every P5 result (`OPEN_WORK.md`, Done). |
| **Not yet done** | A confirmatory run, GPU runs, the language comparison, and the other seven problems. |

## Where to find things

**First time here?** Read [`OVERVIEW.md`](OVERVIEW.md), a one-page summary (10 minutes). Then read `DESIGN.md`, then `RESULTS.md`.

| I want to know… | Read |
|---|---|
| what the study asks and measures | [`DESIGN.md`](DESIGN.md) |
| how the judge and the agent runner work | [`harness/README.md`](harness/README.md) |
| which problems there are, and how each one changed | [`problems/README.md`](problems/README.md) |
| what was found, and how firm it is | [`RESULTS.md`](RESULTS.md) (all numbers: [`results/TABLES.md`](results/TABLES.md)) |
| why the design and the tasks changed | [`CHANGES.md`](CHANGES.md) |
| how to add a task or run a screen | [`CONTRIBUTING.md`](CONTRIBUTING.md) |
| what needs doing next | [`OPEN_WORK.md`](OPEN_WORK.md) |
| a first look at the language question (one-shot kernels on one GPU) | [`gpu_language_probe/FINDINGS.md`](gpu_language_probe/FINDINGS.md) |
| which GPU toolchain features were checked | [`gpu_probes/README.md`](gpu_probes/README.md) |
| what the literature says (working notes, unverified) | [`literature/README.md`](literature/README.md) |
| how each part was reviewed, and the scores | [`reviews/README.md`](reviews/README.md) |
| what earlier versions looked like | [`archive/`](archive/README.md) |

## Before you quote a number

- Every timing was taken on one laptop with three sessions running at once, so the numbers are noisy.
- There were at most 4 sessions per model and task.
- There is no correction for multiple comparisons, and no difference survives one.
- Quote regime scores, not harness scores.

`RESULTS.md` §4 lists the limits, and §5 says what a confirmatory run needs.

## Words used

| Word | Meaning |
|---|---|
| **Session** | One agent working on one task, for 40 or 60 steps. The code calls it a *trial*. |
| **Step** | One reply from the model. |
| **Starter** | The slow, correct kernel the agent begins with. The code calls it the *baseline*. |
| **Expert** | Our own best solution. Agents have beaten it, so it is not an upper bound. |
| **Regime** | One hidden kind of input a task is timed on, for example clustered or already-sorted particles. The code calls it a *workload*. |
| **Speedup** | Starter time divided by the agent's time. 2.0 means twice as fast; below 1.0 means slower. |
| **Regime score** | The geometric mean of the speedups over all regimes. This is the number in the screen tables. |
| **Harness score** | The score shown to the agent during a session. It is never below 1.0, and a failed session counts as 1.0. |
| **Screen 1–4** | The four test runs of 4 Dec. Screen 4 is the last and largest. |
| **Recall** | One model call with no tools and no testing. It measures how much of the speedup comes from memory. |
| **Twin, signal test** | An earlier design, dropped on 3 Dec (`CHANGES.md` §3). |
| **Astra** | Our name for the second reviewer, an OpenAI model. |

More terms (study, the research questions Q1–Q3, model ids) are defined where they are used.

## Folder layout

```
v2/
  README.md      this file
  OVERVIEW.md    one-page summary for newcomers
  DESIGN.md      the design
  RESULTS.md     the findings
  CHANGES.md     the history and its reasons
  CONTRIBUTING.md, OPEN_WORK.md
  harness/       the judge and agent runner (Python package akolbench), the tasks, the tests
  problems/      the problem set and every earlier formulation
  results/       session data, the tables, and the scripts that build them
  literature/    working notes from the literature searches (unverified)
  gpu_probes/    toolchain checks on a GPU (CUDA C++, CUDA.jl, Triton)
  gpu_language_probe/  one-shot kernels in three languages on one T4 GPU: a first, weak look
  reviews/       every independent review, with scores
  archive/       earlier states, kept for the record
```

## Run it

**Rebuild the tables from the data** (needs only Python 3):

```sh
cd v2/results && python3 make_tables.py
```

**Run the harness tests.** You need macOS, the Xcode Command Line Tools, `uv` and Python 3.12. The tests make no API calls and take about 15 minutes.

```sh
cd v2/harness
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -e '.[dev]'
uv venv .track-envs/cpu-python --python 3.12 && uv pip install --python .track-envs/cpu-python/bin/python numpy numba
.venv/bin/python -m pytest -q
```

**Run an agent session:** see `harness/README.md`, "How to run".

The raw session records (about 100 MB) are not in the repository. Ask the author for them.

## Who made this

- **Author:** Abdullah Madoun (GitHub `AbdullahMadoun`). Questions go in a GitHub issue.
- **How it was built:** Claude Code agents (Claude Opus 5.5) wrote the code and documents, under the author's direction.
- **How it was reviewed:** by new Claude Opus 5.5 sessions that had not seen the work (the same model family as the builder) and by Astra (a different vendor). See `reviews/README.md`.
