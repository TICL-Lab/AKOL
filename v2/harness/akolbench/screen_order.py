"""The trial order of a screen: randomized and interleaved across models
(EXPERIMENT_DESIGN §8, Order: "Trials randomized and interleaved across
models and languages over one window").

The order is blocked by replicate: round r holds every (model, task) cell
once, in a random order, and the rounds run one after the other. So each
model's sessions are spread over the whole window (slow drift of the machine
does not fall on one model), and within a round nothing is fixed. The order
depends only on the seed and the lists given, so the same seed and lists
give the same order again.
"""

from __future__ import annotations

import random
import secrets
from typing import Any


def trial_order(models: list[str], tasks: list[str], reps: int, seed: int) -> list[dict[str, Any]]:
    """Every (model, task, replicate) once, replicate rounds in sequence, each round shuffled."""
    if reps < 1 or not models or not tasks:
        raise ValueError("need at least one model, one task and one replicate")
    if len(set(models)) != len(models) or len(set(tasks)) != len(tasks):
        raise ValueError("models and tasks must not repeat")
    rng = random.Random(seed)  # Mersenne Twister: same seed, same order, on any Python 3
    order = []
    for replicate in range(1, reps + 1):
        cells = [(model, task) for model in models for task in tasks]
        rng.shuffle(cells)
        order += [{"model": m, "task": t, "replicate": replicate} for m, t in cells]
    return [dict(row, index=i) for i, row in enumerate(order, start=1)]


def screen_plan(models: list[str], tasks: list[str], reps: int, seed: int | None = None) -> dict[str, Any]:
    """The order with the seed and inputs that reproduce it."""
    seed = secrets.randbits(32) if seed is None else int(seed)
    return {
        "seed": seed,
        "models": list(models),
        "tasks": list(tasks),
        "reps": reps,
        "method": "blocked by replicate; each round's (model, task) cells shuffled with random.Random(seed)",
        "reproduce": "akol screen-order --models " + " ".join(models) + " --tasks " + " ".join(tasks)
                     + f" --reps {reps} --seed {seed}",
        "order": trial_order(models, tasks, reps, seed),
    }
