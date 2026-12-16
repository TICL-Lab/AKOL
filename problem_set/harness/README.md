# Running agents

This folder runs one coding agent on one kernel in one language, records what it does, and turns the records into results. It does not change the agent: each model uses its own tool (Claude Code, Codex, Antigravity, OpenCode).

**Status:** the runner, records, grading and reports pass an end-to-end test with a scripted agent and a stand-in judge. **The box needs Linux and has never run.** Test it first with `session.py check`.

## What happens in a session

```
session.py                                          outside the box
   │  1  cleans the build folders
   │  2  starts judge/serve.sh ──►  front end :8801  ──►  copied judge :8700
   │  3  starts the agent in the box                ▲
   │  4  saves every version of its file            │ the only two ways out
   ▼                                                │
┌─ isolate.py: the box ─────────────────────────────┼───────────┐
│  agent, its one file, the GPU, the compilers      │           │
│  127.0.0.1:8800 ──────────────────────────────────┘           │
│  its model's service, by name ────────────────────────────────┼──► internet
└───────────────────────────────────────────────────────────────┘
```

The agent sees its folder as `/work`. It cannot see this repository, the judge, other sessions, the harness's environment, or any other address.

The judge runs submitted code outside this box, in its own sealed process. We hide our files and other sessions there too, and `check_source.py` rejects solutions that read files.

## Commands

On the GPU machine, after `judge/setup.sh` and `apt install bubblewrap`. Use a whole machine with one GPU, or the agent could use a different card from the judge. Ubuntu 24.04 also needs `sudo sysctl kernel.apparmor_restrict_unprivileged_userns=0`. Default Docker containers block the box.

| Step | Command | Costs money |
|---|---|---|
| 1. Test the box | `python3 session.py check --agent claude` | no |
| 2. Grade the starting versions | `python3 grade.py starters` | no |
| 3. Measure the cost of a call | `python3 ../judge/overhead.py` | no |
| 4. Run one session | `python3 session.py run --kernel gemm --track cpp_cuda --agent claude --model claude-opus-5-5` | **yes** |
| 5. Grade every saved version | `python3 grade.py session <folder>` | no |
| 6. Write its report | `python3 report.py <folder>` | no |
| 7. Plan the pilot | `python3 session.py grid --agent claude --model <model>` | only with `--go` |
| 8. Compare sessions | `python3 report.py --study /var/akol/runs` | no |

After an outage, `session.py resume <folder>` continues the same conversation. `analyze.py` then studies how the agent worked.

## What a session leaves

| In `/var/akol/runs/<session>/` | Content |
|---|---|
| `REPORT.md` | Result, time, cost, and the budget needed to reach each target |
| `session.json` | Model, effort, versions, prompt hash, start and end of each part |
| `prompt.md` | The exact prompt |
| `versions/`, `versions.jsonl` | Every saved version and when it appeared |
| `stream.jsonl` | Everything the agent printed, with arrival times |
| `log/` | Every judge request and answer, and the judge's database |
| `grades/` | The full grade of each version |
| `work/`, `home/` | The agent's folder, and its tool's own records |

## Files

| File | Job |
|---|---|
| `session.py` | Prepares, starts, records and resumes sessions |
| `isolate.py` | The box |
| `agents.py` | How to start each agent and read its records |
| `grade.py` | Grades saved versions and starting versions |
| `metrics.py`, `prices.json` | Time, tokens and cost |
| `bounds.py` | Shortest possible time per kernel on an H200 |
| `report.py` | Session and study tables |
| `analyze.py`, `prompts/` | Omokage's questions G1 to G11, and bug claims that need a run to count |
| `test_harness.py` | The end-to-end test |

## How far to trust each agent's numbers

| Agent | Reader checked against |
|---|---|
| Claude | Records of a real session. Our price table reproduces its reported cost |
| Codex | Token log of real sessions. The rest follows its source code |
| Antigravity | The vendor's documentation only |
| OpenCode | Nothing yet. Its output format is undocumented |

If no token counts are found, reports say "unknown" and never zero. Run one short session per agent and compare with the provider's bill before a study.

## Known limits

- **The API key is in the box,** because the agent's tool needs it. Use a key with a spending limit.
- **The benchmark's own reference solutions** are readable by submitted code while it is graded. Only `check_source.py` stands in the way, and it is a text check, so look for attempts in the records.
- **The agent can edit its tool's records** in its home folder. `stream.jsonl` is ours and it cannot.
- **Compile and run in one command** cannot be separated. Such time has its own label.
- **Bounds use the vendor's peak numbers.** Measured peaks would be lower. Put them in `peaks.json` to use them.
- **Web search:** we turn it off in each tool. A provider could still search on its own side.
