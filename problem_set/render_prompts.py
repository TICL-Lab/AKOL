#!/usr/bin/env python3
"""Render one prompt per kernel and language into ../prompts/problem_set/, and prompts.json, which ties each prompt
to its sources. `--check` fails if a committed prompt differs from its templates."""
import hashlib, json, pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent; OUT = HERE.parent / "prompts" / "problem_set"
T = {"f64": ("double", "Float64", "float"), "i64": ("int64_t", "Int64", "int"), "i32": ("int32_t", "Int32", "int")}
RS = {"f64": "f64", "i64": "i64", "i32": "i32"}

def load(p):
    head, body = p.read_text().split("\n---\n", 1)
    return dict(x.split(": ", 1) for x in head.splitlines()), body.strip()

def args(spec):
    a = [x.split(":") for x in spec.split(", ")]; ptr = lambda t: t.endswith("*"); b = lambda t: t.rstrip("*")
    return {"ARGS_C": ", ".join(f"{T[b(t)][0]}{'*' if ptr(t) else ''} {n}" for n, t in a),
            "ARGS_JL": ", ".join(f"{n}::" + (f"CuVector{{{T[b(t)][1]}}}" if ptr(t) else T[b(t)][1]) for n, t in a),
            "ARGS_PY": ", ".join(f"{n}: " + ("torch.Tensor" if ptr(t) else T[b(t)][2]) for n, t in a),
            "ARGS_N": ", ".join(n for n, t in a),
            "ARGS_RS": ", ".join(f"{n}: " + (f"*mut {RS[b(t)]}" if ptr(t) else RS[b(t)]) for n, t in a)}

def main(check):
    rules = (HERE / "templates/rules.md").read_text().strip(); man, bad = [], []
    for p in json.loads((HERE / "problems.json").read_text())["problems"]:
        k, body = load(HERE / f"templates/kernels/{p['name']}.md")
        for lf in sorted((HERE / "templates/languages").glob("*.md")):
            l, lb = load(lf); path = f"problem_set/{p['name']}/{lf.stem}/{l['file']}"
            s = (f"# Task: make {k['title']} fast in {l['label']}\n\nYou are optimizing one GPU kernel. `{path}` starts as a correct but "
                 f"naive version. Edit only that file.\n\n## What to compute\n\n{body}\n\n## Interface\n\n{lb}\n"
                 f"- Two-dimensional arrays are flat and row-major in every language: element `[i,j]` of an array with `n` columns is at 0-based position `i*n + j`.\n"
                 f"- Keep this name and argument order.\n\n{rules}\n")
            for a, b in {**args(k["args"]), "KERNEL": p["name"], "TOLERANCE": k["tolerance"], "PRECISION": k["precision"], "FORBIDDEN": k["forbidden"]}.items():
                s = s.replace("{{" + a + "}}", b)
            assert "{{" not in s, (p["name"], lf.stem)
            f = OUT / p["name"] / f"{lf.stem}.md"
            if check: bad += [] if f.exists() and f.read_text() == s else [str(f)]
            else: f.parent.mkdir(parents=True, exist_ok=True); f.write_text(s)
            man.append(dict(prompt=f"prompts/problem_set/{p['name']}/{lf.stem}.md", sha256=hashlib.sha256(s.encode()).hexdigest(), problem=p["id"], language=l["language"], level=l["level"],
                templates=[f"problem_set/templates/kernels/{p['name']}.md", f"problem_set/templates/languages/{lf.name}", "problem_set/templates/rules.md"],
                defined_by=[x["url"] for x in p["hpcagent_bench"]["files"][:3]], omokage_row=p["omokage"] and p["omokage"]["figure2_row"]))
    text = json.dumps(man, indent=1) + "\n"; mf = HERE / "prompts.json"
    if check: bad += [] if mf.read_text() == text else [str(mf)]
    else: mf.write_text(text)
    print(f"{len(man)} prompts", "OUT OF DATE: " + ", ".join(bad) if bad else "ok"); return bool(bad)

sys.exit(main("--check" in sys.argv))
