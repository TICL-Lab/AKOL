#!/usr/bin/env python3
"""Render one prompt per kernel and language into ../prompts/problem_set/, and prompts.json, which ties each prompt
to its sources. `--check` fails if a committed prompt differs from its templates."""

import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "prompts" / "problem_set"
T = {
    "f64": ("double", "Float64", "float"),
    "i64": ("int64_t", "Int64", "int"),
    "i32": ("int32_t", "Int32", "int"),
}


def load(p):
    head, body = p.read_text().split("\n---\n", 1)
    return dict(x.split(": ", 1) for x in head.splitlines()), body.strip()


def args(k):
    """Argument lists. Native tracks follow HPCAgent-Bench's ABI (hpcagent_bench/docs/abi_contract.md, Sec. 4 and 5): pointers
    sorted by name, then scalars sorted by name, then the workspace pair. Python tracks follow its NumPy reference."""
    a = [x.split(":") for x in k["args"].split(", ")]
    out = k["outputs"].split()
    a = sorted(x for x in a if x[1][-1] == "*") + sorted(x for x in a if x[1][-1] != "*")
    ptr = lambda t: t[-1] == "*"
    b = lambda t: t.rstrip("*")
    c = [
        ("" if ptr(t) and n in out else "const ")
        + T[b(t)][0]
        + (" *__restrict__ " if ptr(t) else " ")
        + n
        for n, t in a
    ]
    rs = [f"{n}: " + (("*mut " if n in out else "*const ") if ptr(t) else "") + b(t) for n, t in a]
    return {
        "ARGS_C": ", ".join(
            c + ["uint8_t *__restrict__ workspace", "const int64_t workspace_size"]
        ),
        "ARGS_RS": ", ".join(rs + ["workspace: *mut u8", "workspace_size: i64"]),
        "ARGS_JL": ", ".join(
            f"{n}::" + (f"CuVector{{{T[b(t)][1]}}}" if ptr(t) else T[b(t)][1]) for n, t in a
        ),
        "ARGS_CUBE": ", ".join(f"{n}: " + ("&Handle" if ptr(t) else b(t)) for n, t in a),
        "ARGS_N": ", ".join(n for n, t in a),
        "SYMBOL": k["symbol"],
        "PYNAME": k["pyname"],
        "PYARGS": ", ".join(k["pyargs"].split()),
        "OUTPUTS": ", ".join(f"`{n}`" for n in out),
    }


def main(check):
    rules = (HERE / "templates/rules.md").read_text().strip()
    man, bad = [], []
    for p in json.loads((HERE / "problems.json").read_text())["problems"]:
        k, body = load(HERE / f"templates/kernels/{p['name']}.md")
        for lf in sorted((HERE / "templates/languages").glob("*.md")):
            l, lb = load(lf)
            path = f"problem_set/{p['name']}/{lf.stem}/{l['file']}"
            s = (
                f"# Task: make {k['title']} fast in {l['label']}\n\nYou are optimizing one GPU kernel. `{path}` starts as a correct but "
                f"naive version. Edit only that file.\n\n## What to compute\n\n{body}\n\n## Interface\n\n{lb}\n"
                + (
                    "- Two-dimensional arrays are flat and row-major in every language: element `[i,j]` of an array with `n` columns is at 0-based position `i*n + j`.\n"
                    if lf.stem not in ("python_triton", "python_warp")
                    else "- Two-dimensional arrays are row-major and keep their two-dimensional shape.\n"
                )
                + f"- Keep this name and argument order.\n\n{rules}\n"
            )
            for a, b in {
                **args(k),
                "KERNEL": p["name"],
                "TOLERANCE": k["tolerance"],
                "PRECISION": k["precision"],
                "FORBIDDEN": k["forbidden"],
            }.items():
                s = s.replace("{{" + a + "}}", b)
            assert "{{" not in s, (p["name"], lf.stem)
            f = OUT / p["name"] / f"{lf.stem}.md"
            if check:
                bad += [] if f.exists() and f.read_text() == s else [str(f)]
            else:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(s)
            man.append(
                dict(
                    prompt=f"prompts/problem_set/{p['name']}/{lf.stem}.md",
                    sha256=hashlib.sha256(s.encode()).hexdigest(),
                    problem=p["id"],
                    language=l["language"],
                    level=l["level"],
                    judge=l["judge"],
                    templates=[
                        f"problem_set/templates/kernels/{p['name']}.md",
                        f"problem_set/templates/languages/{lf.name}",
                        "problem_set/templates/rules.md",
                    ],
                    defined_by=[x["url"] for x in p["hpcagent_bench"]["files"][:3]],
                    omokage_row=p["omokage"] and p["omokage"]["figure2_row"],
                )
            )
    text = json.dumps(man, indent=1) + "\n"
    mf = HERE / "prompts.json"
    if check:
        bad += [] if mf.read_text() == text else [str(mf)]
    else:
        mf.write_text(text)
    print(f"{len(man)} prompts", "OUT OF DATE: " + ", ".join(bad) if bad else "ok")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv))
