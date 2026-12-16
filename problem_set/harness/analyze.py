#!/usr/bin/env python3
"""Study how an agent worked, as Omokage does (arXiv:2611.39217, Sec. 4.5 and 4.6, App. A).

  analyze.py prepare <session folder>                     write the session as a readable timeline; no model, no cost
  analyze.py investigate <session folder> --model <m>     a model reads it, answers goals G1 to G11, and lists bug claims
  analyze.py verify <session folder> --model <m>          a model must reproduce each claim with a real run

The last two use Claude Code in the same box as the agents, and cost money. A person reviews every reproduced bug."""

import argparse
import json
import pathlib
import re
import shutil
import subprocess
import uuid

import grade
import isolate
import metrics
import session
from agents import AGENTS, program_paths

PROMPTS = pathlib.Path(__file__).resolve().parent / "prompts"
ERROR = re.compile(
    r"error:|\bFAIL|Segmentation|Traceback|\"correct\": (false|\"no\")|panicked", re.I
)
LOOP = re.compile(r"\bfor\s+\w+\s+in\b|\bwhile\b|\bseq\s+\d")


def plain(*names):
    """For copytree: skip these names, and any pipe, socket or link the agent left behind."""

    def ignore(folder, entries):
        paths = {n: pathlib.Path(folder) / n for n in entries}
        odd = [n for n, p in paths.items() if p.is_symlink() or not (p.is_file() or p.is_dir())]
        return {*odd, *(n for n in entries if n in names)}

    return ignore


def result_of(path):
    """The text of a file that a model wrote in its box, or None."""
    return path.read_text() if path.is_file() and not path.is_symlink() else None


def prepare(root):
    """analysis/: the timeline, the numbers, and the agent's folder before and after."""
    meta, data = metrics.load(root)
    clock = metrics.Clock(meta["parts"], data["waits"])
    out = root / "analysis"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    steps = [dict(t=c["start"], call=c) for c in data["tools"]] + [
        dict(t=x["t"], text=x["text"]) for x in data["text"]
    ]
    lines = [
        "# Timeline",
        "",
        "Labels are mechanical and sometimes wrong. Long inputs and outputs are cut.",
        "",
    ]
    for i, s in enumerate(sorted(steps, key=lambda s: s["t"]), 1):
        minute = clock(s["t"]) / 60
        if "text" in s:
            lines += [f"## Step {i}, minute {minute:.1f}: message", "", s["text"][:3000], ""]
            continue
        c = s["call"]
        marks = " ERROR-FLAG" * bool(ERROR.search(c["output"])) + " ENUMERATION" * bool(
            LOOP.search(c["command"])
        )
        took = f"{c['end'] - c['start']:.0f} s" if c["end"] else "not finished"
        lines += [
            f"## Step {i}, minute {minute:.1f}: {c['name']} ({metrics.kind(c)}, {took}){marks}",
            "",
        ]
        lines += [
            "````",
            c["command"][:3000],
            "````",
            "Output:",
            "````",
            c["output"][:1500],
            "````",
            "",
        ]
    (out / "timeline.md").write_text("\n".join(lines))
    (out / "numbers.json").write_text(json.dumps(metrics.measure(root), indent=1))
    if (root / "report.json").exists():  # results without our bound, which may be wrong
        report = json.loads((root / "report.json").read_text())
        points = [
            {k: p[k] for k in ("version", "minutes", "graded", "correct", "score")}
            for p in report["curve"]
        ]
        result = dict(
            official_score=report["official_score"],
            naive_score=report["naive_score"],
            versions=points,
        )
        (out / "results.json").write_text(json.dumps(result, indent=1))
    shutil.copytree(root / "work", out / "final", ignore=plain("build", "target"))
    shutil.copytree(root / "versions", out / "versions")
    shutil.copyfile(root / "prompt.md", out / "TASK.md")
    shutil.copyfile(PROMPTS / "goals.md", out / "GOALS.md")
    return out


def ask(folder, prompt, model, log):
    """One Claude Code run in the box, with `folder` as its whole world. It has no judge."""
    agent = AGENTS["claude"]
    program, folders = program_paths(agent.program)
    show, hide = session.visible(folders)
    box = log.parent / f"{log.stem}-box"
    shutil.rmtree(box, ignore_errors=True)
    (box / "home").mkdir(parents=True)
    shutil.copytree(folder, box / "work", symlinks=True)
    command = agent.command(model, agent.effort, prompt, str(uuid.uuid4()), False)
    env = session.environment(agent, "cpp_cuda", "analysis")
    with open(log, "w") as out:
        started = isolate.start(
            [str(program), *command[1:]],
            env,
            box,
            9,
            agent.hosts,
            show,
            hide,
            stdout=out,
            stderr=subprocess.STDOUT,
        )
        started[0].wait()
        for s in started[1]:
            s.close()
    return box / "work"


def investigate(root, model):
    folder = prepare(root)
    work = ask(
        folder, (PROMPTS / "investigator.md").read_text(), model, root / "investigator.jsonl"
    )
    for name in ("investigation.md", "investigation.json"):
        text = result_of(work / name)
        if text is None:
            raise SystemExit(f"the investigator wrote no {name}; see investigator.jsonl")
        (folder / name).write_text(text)
    print((folder / "investigation.md").read_text())


def verify(root, model):
    claims = json.loads((root / "analysis" / "investigation.json").read_text())["bug_claims"]
    verdicts = []
    for number, claim in enumerate(claims, 1):
        folder = root / "bugs" / f"claim-{number}"
        shutil.rmtree(folder, ignore_errors=True)
        shutil.copytree(root / "work", folder, ignore=plain())
        (folder / "CLAIM.json").write_text(json.dumps(claim, indent=1))
        shutil.copyfile(root / "prompt.md", folder / "TASK.md")
        starter = next((root / "versions").glob("0000-*"))
        shutil.copyfile(starter, folder / f"starter{starter.suffix}")
        work = ask(
            folder,
            (PROMPTS / "bug_verifier.md").read_text(),
            model,
            root / "bugs" / f"claim-{number}.jsonl",
        )
        text = result_of(work / "VERDICT.json")
        found = json.loads(text) if text else dict(verdict="untestable", notes="none written")
        verdicts.append(dict(found, claim=claim))
    (root / "bugs.json").write_text(json.dumps(verdicts, indent=1))
    for v in verdicts:
        print(v["verdict"], "-", v["claim"].get("claim"))
    print("A person must review every claim marked `reproduced`.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("what", choices=["prepare", "investigate", "verify"])
    ap.add_argument("folder", type=pathlib.Path)
    ap.add_argument("--model", default="")
    a = ap.parse_args()
    folder = a.folder.resolve()
    if a.what == "prepare":
        print(prepare(folder))
    elif not a.model:
        ap.error("--model is needed")
    else:
        with grade.machine_lock():
            (investigate if a.what == "investigate" else verify)(folder, a.model)
