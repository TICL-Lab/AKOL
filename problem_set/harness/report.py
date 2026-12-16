#!/usr/bin/env python3
"""Turn finished sessions into tables.

  report.py <session folder>      REPORT.md and report.json for one session
  report.py --study <folder>      compares all sessions in a folder, by language and level

Run grade.py on each session first: it grades every saved version, which gives the best result so far at each moment."""

import argparse
import json
import math
import pathlib
import sqlite3
import statistics

import bounds
import grade
import metrics

MINUTES = [15, 30, 60, 120, 240]
DOLLARS = [1, 5, 10, 25]
TARGETS = ["first correct", "90% of own best", "25% of the bound", "50% of the bound"]


def official(root, episode):
    """The benchmark's result: the judge's record of the last submission in the session that passed every check. It
    keeps the credit and the suspect mark on the `submit` row; its paired `final` row has no mark."""
    path = root / "log" / "grades.db"
    if not path.exists():
        return None
    query = """SELECT correct, credited_speedup, suspect FROM grades_flat
               WHERE label = ? AND kind = 'submit' ORDER BY ts_ms, id"""
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        rows = [r for r in db.execute(query, (episode,)) if r[0] == 1 and not r[2] and r[1] > 0]
    return rows[-1][1] if rows else None


def curve(root, meta, data):
    """One point per saved version, in order: when it appeared, what had been spent, and how good it is."""
    clock = metrics.Clock(meta["parts"], data["waits"])
    points = []
    versions = [json.loads(line) for line in (root / "versions.jsonl").read_text().splitlines()]
    for v in sorted(versions, key=lambda v: v["t"]):
        path = root / "grades" / f"{v['sha']}.json"
        result = json.loads(path.read_text()) if path.exists() else None
        tokens, cost = metrics.spent_until(v["t"], data, meta["model"])
        good = bool(result and result["correct"] and not result["suspect"])
        points.append(
            dict(
                version=v["number"],
                sha=v["sha"],
                minutes=clock(v["t"]) / 60,
                tokens=tokens,
                cost=cost,
                graded=result is not None,
                correct=good,
                score=result["score"] if good else None,
                share=bounds.share(meta["kernel"], result["inputs"]) if good else None,
            )
        )
    return points


def reached(points, test):
    """What had been spent at the first version that passes `test`, or None."""
    p = next((p for p in points if p["correct"] and test(p)), None)
    return p and {k: p[k] for k in ("version", "minutes", "tokens", "cost")}


def best_by(points, key, limit):
    good = [p for p in points if p["correct"] and p[key] is not None and p[key] <= limit]
    return max((p["score"] for p in good), default=None), max(
        (p["share"] or 0 for p in good), default=None
    )


def build(root):
    meta, data = metrics.load(root)
    numbers = metrics.measure(root)
    points = curve(root, meta, data)
    naive = points[0]["score"]  # version 0 is the starting version
    own = [p for p in points[1:] if p["correct"]]
    best = max(own, key=lambda p: p["score"], default=None)
    beats = lambda p: p["version"] > 0 and (naive is None or p["score"] > naive)  # noqa: E731
    targets = {
        "first correct": reached(points, beats),
        "90% of own best": best
        and reached(points[1:], lambda p: p["score"] >= 0.9 * best["score"]),
        "25% of the bound": reached(points, lambda p: (p["share"] or 0) >= 0.25),
        "50% of the bound": reached(points, lambda p: (p["share"] or 0) >= 0.50),
    }
    active = numbers["active_seconds"] / 60
    budgets = [
        dict(budget=f"{m} min", values=best_by(points, "minutes", m)) for m in MINUTES if m < active
    ]
    if numbers["cost"] is not None:
        budgets += [
            dict(budget=f"${d}", values=best_by(points, "cost", d))
            for d in DOLLARS
            if d < numbers["cost"]
        ]
    budgets.append(dict(budget="end", values=best_by(points, "minutes", math.inf)))
    result = dict(
        session={
            k: meta[k]
            for k in ("id", "kernel", "track", "agent", "model", "effort", "number", "cap_minutes")
        },
        ended=[p["ended"] for p in meta["parts"]],
        official_score=official(root, meta["id"]),
        naive_score=naive,
        best=best,
        ungraded=sum(not p["graded"] for p in points),
        targets=targets,
        budgets=budgets,
        minutes_after_last_gain=best and active - best["minutes"],
        numbers=numbers,
        curve=points,
    )
    (root / "report.json").write_text(json.dumps(result, indent=1) + "\n")
    (root / "REPORT.md").write_text(page(result))
    return result


def show(value, form="{:.3g}"):
    return "unknown" if value is None else form.format(value)


def page(r):
    s, n = r["session"], r["numbers"]
    tokens = n["tokens"]
    split = ", ".join(
        f"{k} {v / 60:.1f}" for k, v in sorted(n["tool_split_seconds"].items(), key=lambda x: -x[1])
    )
    best = r["best"]
    lines = [f"# {s['kernel']}, {s['track']}, {s['agent']} ({s['model']}), run {s['number']}", ""]
    if r["ungraded"]:
        lines += [
            f"**{r['ungraded']} saved versions are not graded.** Run `grade.py session` again.",
            "",
        ]
    lines += [
        "| | |",
        "|---|---|",
        f"| Official score (last correct submit) | {show(r['official_score'], '{:.3g}x') if r['official_score'] else 'none'} |",
        f"| Starting version | {show(r['naive_score'], '{:.3g}x')} |",
        f"| Best saved version | {show(best and best['score'], '{:.3g}x') if best else 'none correct'} |",
        f"| Best share of the hardware bound | {show(best and best['share'], '{:.1%}') if best else 'none correct'} |",
        f"| Active time (min) | {n['active_seconds'] / 60:.1f}: model {n['model_seconds'] / 60:.1f}, tools {n['tool_seconds'] / 60:.1f} |",
        f"| Tool time by kind (min) | {split or 'none'} |",
        f"| Time after the last gain (min) | {show(r['minutes_after_last_gain'], '{:.1f}')} |",
        "| Tokens | "
        + (", ".join(f"{k} {v:,}" for k, v in tokens.items()) if tokens else "unknown")
        + " |",
        f"| Cost at list price | {show(n['cost'], '${:.2f}')} (agent's own estimate: {show(n['agent_reported_cost'], '${:.2f}')}) |",
        f"| `score` and `submit` calls | {n['scores']} and {n['submits']} |",
        f"| How it ended | {'; '.join(r['ended'])} |",
        "",
        "## Budget needed to reach a result",
        "",
        "| Result | Version | Active min | Tokens | Cost |",
        "|---|---|---|---|---|",
    ]
    for name, t in r["targets"].items():
        row = (
            "not reached | | |"
            if not t
            else (
                f"{t['version']} | {t['minutes']:.1f} | {show(t['tokens'], '{:,}')} | {show(t['cost'], '${:.2f}')}"
            )
        )
        lines.append(f"| {name} | {row} |")
    lines += [
        "",
        "## Result for a given budget",
        "",
        "| Budget | Best score | Share of bound |",
        "|---|---|---|",
    ]
    for b in r["budgets"]:
        score, share = b["values"]
        lines.append(
            f"| {b['budget']} | {show(score, '{:.3g}x') if score else 'none correct'} | {show(share, '{:.1%}')} |"
        )
    return "\n".join(lines) + "\n"


def median_or_not(values):
    """Median over all sessions. A session that never got there counts as infinitely late, not as missing."""
    m = statistics.median(math.inf if v is None else v for v in values)
    return "not reached" if math.isinf(m) else f"{m:.0f}"


def study(folder):
    prompts = json.loads((grade.PROBLEMS / "prompts.json").read_text())
    level = {pathlib.Path(p["prompt"]).stem: (p["language"], p["level"]) for p in prompts}
    results = [
        build(p.parent)
        for p in sorted(folder.glob("*/session.json"))
        if json.loads(p.read_text())["parts"]
    ]
    capped = [r for r in results if r["session"]["cap_minutes"]]
    results = [r for r in results if not r["session"]["cap_minutes"]]
    groups = {}
    for r in results:
        s = r["session"]
        groups.setdefault(
            (f"{s['agent']} ({s['model']})", *level[s["track"]], s["track"]), []
        ).append(r)
    lines = [
        "# Study so far",
        "",
        f"{len(results)} uncapped sessions, {len(capped)} capped ones (left out below).",
        "",
    ]
    lines += [
        "Sessions that never reach a result count as not reached. Scores are geometric means over sessions, with 1 for"
    ]
    lines += [
        "a session without a correct submission. Compare rows only when they cover the same kernels.",
        "",
    ]
    lines += [
        "| Agent | Language | Level | Track | Kernels | Sessions | Solved | Score |",
        "|---" * 8 + "|",
    ]
    for (agent, language, lv, track), rs in sorted(groups.items()):
        score = math.exp(statistics.mean(math.log(r["official_score"] or 1) for r in rs))
        solved = sum(r["official_score"] is not None for r in rs)
        kernels = len({r["session"]["kernel"] for r in rs})
        lines.append(
            f"| {agent} | {language} | {lv} | `{track}` | {kernels} | {len(rs)} | {solved} | {score:.3g}x |"
        )
    lines += ["", "## Median active minutes to reach each result (share of sessions that did)", ""]
    lines += ["| Agent | Track | " + " | ".join(TARGETS) + " |", "|---" * (len(TARGETS) + 2) + "|"]
    for (agent, _, _, track), rs in sorted(groups.items()):
        cells = []
        for name in TARGETS:
            times = [r["targets"][name] and r["targets"][name]["minutes"] for r in rs]
            cells.append(
                f"{median_or_not(times)} ({sum(t is not None for t in times)}/{len(times)})"
            )
        lines.append(f"| {agent} | `{track}` | " + " | ".join(cells) + " |")
    (folder / "STUDY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("folder", type=pathlib.Path)
    ap.add_argument("--study", action="store_true")
    a = ap.parse_args()
    if a.study:
        study(a.folder.resolve())
    else:
        build(a.folder.resolve())
        print((a.folder / "REPORT.md").read_text())
