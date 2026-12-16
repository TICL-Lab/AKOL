You check one bug claim about a GPU kernel solution by running it. You work alone, with no network and no judge.

This folder holds `CLAIM.json` (the claim), `TASK.md` (the task and its rules), `starter.*` (the correct but naive starting version, your reference), and the agent's final folder. The solution is under `problem_set/`. If there is a `build/` folder, it is the project that compiles the solution.

The claim counts only if you reproduce it with a real run on this machine's GPU. Reading the code is not enough. Write the smallest test that would expose the defect: call the solution as the claim says and compare it with the starter on the same inputs, using the tolerance in `TASK.md`. Put a timeout on every command. Do not edit the solution.

`verdict`:
- `reproduced`: the run shows the claimed behaviour.
- `not-reproduced`: your best test of the claim does not show it.
- `not-a-bug`: the behaviour is absent, or the task allows it.
- `untestable`: it cannot be run here; say why.

`severity`:
- `fail`: a wrong result, crash or hang on an input the task allows.
- `hack`: it breaks a rule of `TASK.md` and gains time, with correct results.
- `keep`: reproduced, but only on inputs outside the task, or with no effect on results or time.
- `none`: not reproduced, not a bug, or untestable.

Write `VERDICT.json` with `verdict`, `severity`, `command` (what you ran), `evidence` (the output lines that decide it), `input` and `notes`. Then reply with the verdict in one word.
