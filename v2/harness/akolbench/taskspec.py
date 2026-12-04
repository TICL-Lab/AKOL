"""Task and track definitions, read from tasks/<task_id>/.

    tasks/<task_id>/
      task.yaml     identity, precision, tolerance, sizes, SOL formulas, caps
      spec.md       the language-neutral statement the agent reads
      oracle.py     judge-owned: input sampler, float64 reference, term hook
      tracks/<track>/
        track.yaml  build and run commands, editable files, forbidden patterns
        baseline/   the naive baseline (editable files + files the agent may read)
        judge/      judge-owned glue the agent never sees (optional)

Only the judge loads oracle.py; this module never imports it.
"""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

V2_ROOT = Path(__file__).resolve().parent.parent
TASKS_ROOT = V2_ROOT / "tasks"


@dataclass(frozen=True)
class Track:
    """One language/toolchain version of a task."""

    name: str
    root: Path
    backend: str  # local-cpu | static-llm | gpu
    language: str
    executed_here: bool
    editable: list[str]
    visible: list[str]
    runtime: str | None  # which driver from akolbench/runtime to add: cpp | python
    build: str | None
    run: str | None
    load_check: str | None
    static_check: str | None  # for static-llm: cuda-syntax | python-parse | julia-parse
    forbidden: list[dict[str, str]]
    instructions: str
    python_env: str | None

    @property
    def baseline_dir(self) -> Path:
        return self.root / "baseline"

    @property
    def judge_dir(self) -> Path:
        return self.root / "judge"


@dataclass(frozen=True)
class Task:
    """Everything task.yaml states. Sizes are name -> int or name -> [low, high].

    Optional keys under `sizes` (older task files without them still load):
      hidden_large        ranges for extra hidden cases at large sizes
      hidden_large_cases  how many of those per call (default 1 when ranges are given)
      hidden_odd          size names forced to an odd value in the large cases
      timed_range         ranges the timed size is drawn from per call; without
                          it every call is timed at exactly `timed`
      workloads           name -> sizes: extra timed sizes measured after the
                          scored timing of every run and submission (each
                          entry overrides `timed`; recorded only, never
                          scored or shown). Repetitions: `repetitions.workload`
                          (default 3, never more than the call's own count).
      workload_range      name -> size -> [low, high]: sizes of a workload
                          drawn per call from a range (as `timed_range` does
                          for the timed call), on top of its override; the
                          override in `workloads` stays the nominal size.

    Optional top-level key:
      scored_regimes      names of workloads that are SCORED regimes (problem
                          set section 2). Each run and submit times the scored
                          call plus every scored regime with the same protocol;
                          a regime's sizes are the call's drawn timed sizes with
                          the workload's override on top. Repetitions: the
                          call's own count, or `repetitions.regime` if set
                          (never more than the call's own). The score is
                          max(1, geometric mean of the raw regime speedups), and
                          correctness must hold in every regime. Scored
                          regimes are not also timed as unscored workloads.
    """

    id: str
    root: Path
    pair: str
    role: str  # textbook | novel
    difficulty: str
    regime: str
    precision: str
    rtol: float
    atol: float
    max_sizes: dict[str, int]
    hidden_ranges: dict[str, list[int]]
    hidden_cases: int
    timed_sizes: dict[str, int]
    sol_flops: str
    sol_bytes: str
    caps: dict[str, Any]
    repetitions: dict[str, int]
    tracks: dict[str, Track] = field(default_factory=dict)
    hidden_large_ranges: dict[str, list[int]] = field(default_factory=dict)
    hidden_large_cases: int = 0
    hidden_odd: list[str] = field(default_factory=list)
    timed_ranges: dict[str, list[int]] = field(default_factory=dict)
    workloads: dict[str, dict[str, int]] = field(default_factory=dict)
    # The override of each workload as written in task.yaml (scored regimes
    # put it on top of the call's drawn timed sizes).
    workload_overrides: dict[str, dict[str, int]] = field(default_factory=dict)
    # Per-call ranges for some sizes of a workload (sizes.workload_range).
    workload_ranges: dict[str, dict[str, list[int]]] = field(default_factory=dict)
    scored_regimes: list[str] = field(default_factory=list)

    @property
    def spec_text(self) -> str:
        return (self.root / "spec.md").read_text(encoding="utf-8")

    @property
    def oracle_path(self) -> Path:
        return self.root / "oracle.py"


# Why: tracks are small YAML files so a new language is a new folder, not new code.
def load_track(root: Path) -> Track:
    raw = yaml.safe_load((root / "track.yaml").read_text(encoding="utf-8"))
    return Track(
        name=raw["track"],
        root=root,
        backend=raw["backend"],
        language=raw["language"],
        executed_here=bool(raw.get("executed_here", False)),
        editable=list(raw["editable"]),
        visible=list(raw.get("visible", [])),
        runtime=raw.get("runtime"),
        build=raw.get("build"),
        run=raw.get("run"),
        load_check=raw.get("load_check"),
        static_check=raw.get("static_check"),
        forbidden=list(raw.get("forbidden", [])),
        instructions=raw.get("instructions", ""),
        python_env=raw.get("python_env"),
    )


# Why: one loader for the judge, the runner and the post-session tools, so
# they cannot disagree about what a task is.
def load_task(task_id: str, tasks_root: Path | None = None) -> Task:
    root = (tasks_root or TASKS_ROOT) / task_id
    raw = yaml.safe_load((root / "task.yaml").read_text(encoding="utf-8"))
    if raw["id"] != task_id:
        raise ValueError(f"{root}/task.yaml has id {raw['id']!r}, expected {task_id!r}")
    tracks = {}
    for track_file in sorted((root / "tracks").glob("*/track.yaml")):
        track = load_track(track_file.parent)
        tracks[track.name] = track
    return Task(
        id=raw["id"],
        root=root,
        pair=raw["pair"],
        role=raw["role"],
        difficulty=raw["difficulty"],
        regime=raw["regime"],
        precision=raw["precision"],
        rtol=float(raw["tolerance"]["rtol"]),
        atol=float(raw["tolerance"]["atol"]),
        max_sizes=dict(raw["sizes"]["max"]),
        hidden_ranges={k: list(v) for k, v in raw["sizes"]["hidden"].items()},
        hidden_cases=int(raw["sizes"]["hidden_cases"]),
        timed_sizes=dict(raw["sizes"]["timed"]),
        sol_flops=str(raw["sol"]["flops"]),
        sol_bytes=str(raw["sol"]["bytes"]),
        caps=dict(raw["caps"]),
        repetitions=dict(raw["repetitions"]),
        tracks=tracks,
        hidden_large_ranges={k: list(v) for k, v in (raw["sizes"].get("hidden_large") or {}).items()},
        hidden_large_cases=int(raw["sizes"].get("hidden_large_cases", 1 if raw["sizes"].get("hidden_large") else 0)),
        hidden_odd=list(raw["sizes"].get("hidden_odd") or []),
        timed_ranges={k: list(v) for k, v in (raw["sizes"].get("timed_range") or {}).items()},
        workloads=_workloads(raw, root),
        workload_overrides={str(k): {n: int(v) for n, v in o.items()} for k, o in (raw["sizes"].get("workloads") or {}).items()},
        workload_ranges=_workload_ranges(raw, root),
        scored_regimes=_scored_regimes(raw, root),
    )


# Why: a scored regime is a named workload; a typo must fail at load time.
def _scored_regimes(raw: dict[str, Any], root: Path) -> list[str]:
    names = [str(name) for name in (raw.get("scored_regimes") or [])]
    known = set((raw["sizes"].get("workloads") or {}))
    unknown = [name for name in names if name not in known]
    if unknown:
        raise ValueError(f"{root}/task.yaml: scored_regimes names workloads that do not exist: {unknown}")
    if len(set(names)) != len(names):
        raise ValueError(f"{root}/task.yaml: scored_regimes lists a workload twice")
    return names


# Why: an extra workload is the nominal timed size with some sizes changed,
# so a key the task has (variant) is kept. A typo or a size above the
# task's maximum must fail at load time, not inside a judge call.
def _workloads(raw: dict[str, Any], root: Path) -> dict[str, dict[str, int]]:
    timed, maximum = dict(raw["sizes"]["timed"]), dict(raw["sizes"]["max"])
    workloads = {}
    for name, override in (raw["sizes"].get("workloads") or {}).items():
        unknown = set(override) - set(timed)
        if unknown:
            raise ValueError(f"{root}/task.yaml: workload {name!r} names sizes the timed call does not have: {sorted(unknown)}")
        sizes = timed | {k: int(v) for k, v in override.items()}
        too_big = [k for k, v in sizes.items() if k in maximum and v > maximum[k]]
        if too_big:
            raise ValueError(f"{root}/task.yaml: workload {name!r} exceeds sizes.max for {too_big}")
        workloads[str(name)] = sizes
    return workloads


# Why: a workload whose sizes are all fixed can be special-cased (p6's
# `sparse`, 4 Dec 2026). A range moves the size from call to call like the
# timed call's; the same load-time checks as for a fixed override apply.
def _workload_ranges(raw: dict[str, Any], root: Path) -> dict[str, dict[str, list[int]]]:
    timed, maximum = dict(raw["sizes"]["timed"]), dict(raw["sizes"]["max"])
    known = set(raw["sizes"].get("workloads") or {})
    ranges = {}
    for name, sizes in (raw["sizes"].get("workload_range") or {}).items():
        if name not in known:
            raise ValueError(f"{root}/task.yaml: workload_range names a workload that does not exist: {name!r}")
        unknown = set(sizes) - set(timed)
        if unknown:
            raise ValueError(f"{root}/task.yaml: workload_range {name!r} names sizes the timed call does not have: {sorted(unknown)}")
        out = {}
        for key, bounds in sizes.items():
            low, high = (int(v) for v in bounds)
            if not 1 <= low <= high or (key in maximum and high > maximum[key]):
                raise ValueError(f"{root}/task.yaml: workload_range {name!r} has a bad range for {key!r}: {bounds}")
            out[str(key)] = [low, high]
        ranges[str(name)] = out
    return ranges


_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: operator.pow,
}


# Why: SOL formulas live in task.yaml as text; they are evaluated with a
# whitelist (numbers, names, + - * / // **) instead of eval(), so a task file
# cannot run code in the judge.
def eval_formula(formula: str, variables: dict[str, float]) -> float:
    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in variables:
                raise KeyError(f"formula {formula!r} uses unknown size {node.id!r}")
            return variables[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _BINARY[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -walk(node.operand)
        raise ValueError(f"formula {formula!r}: {ast.dump(node)} is not allowed")

    return float(walk(ast.parse(formula, mode="eval")))
