#!/usr/bin/env python3
"""Build the AKOL problem set from pinned sources. Standard library, git and pdftotext only.

  build.py --repo <HPCAgent-Bench clone> --fig2 <attainment.pdf from the arXiv source of 2611.39217v1>
  build.py --verify     re-download every pinned HPCAgent-Bench file and compare its sha256

Generated: problems.json, omokage_cells.csv, hpcagent_results.csv, PROBLEMS.md. Edit this file, not those.
"""

import argparse
import csv
import hashlib
import html
import json
import pathlib
import re
import statistics
import subprocess
import sys
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
COMMIT = "8cf7e4bc0ca71f30e0f3a0337cb9f81ab1afb0ff"
REPO = "spcl/HPCAgent-Bench"
SC = "hpcagent_bench/benchmarks/scientific_computing"
LEADERBOARD = "web/public/data/leaderboard.json"
FIG2_SHA = "c46e457f15ef51a02748037e566bd230579a1051247b63079d86e64c66037f83"
MODELS = [
    "Fable 5.2",
    "Fable 5.1",
    "Opus 5.5",
    "Sonnet 5.5",
    "Haiku 5.5",
    "Haiku 4.5",
    "Gemini 4 Neon",
    "Gemini 4 Carbon",
    "Gemini 4 Argon",
    "GPT-6.2 Astra",
    "GPT-6 Astra",
    "GPT-6.2 Sol",
    "GPT-6.1 Sol",
    "GPT-6 Sol",
    "GPT-5.6 Terra",
    "GPT-6 Luna",
    "Kimi K3.1P",
    "Kimi K3",
    "GLM-5.2",
    "GLM-5.3F",
    "DS-V4F",
    "DS-V4F-R",
    "Qwen3.8",
    "Qwen3.6",
    "MiMo-2.6P",
    "Seed-36B",
    "Nemo 3U",
    "Nemo 3.5S",
]
# x centres (pt) of the 28 columns in Figure 2's PDF, from the column headers
XS = [
    86,
    100.6,
    115.2,
    129.8,
    144.5,
    159.1,
    177.6,
    192.3,
    206.9,
    225.5,
    240.1,
    254.7,
    269.4,
    284,
    298.6,
    313.3,
    336.8,
    351.5,
    366.1,
    380.7,
    395.3,
    410,
    424.6,
    439.2,
    453.8,
    468.5,
    483.1,
    497.7,
]

# id, tier, core six, HPCAgent folder, Omokage row, upstream, main technique, others, technique basis, Table 2, notes
P = [
    (
        "gemm",
        "easy",
        True,
        "dense_linear_algebra/gemm",
        "gemm",
        "PolyBench/C 4.2.1 gemm (via NPBench)",
        "tiling for data reuse",
        ["register and shared-memory blocking", "wide loads"],
        "judgment: from the code",
        ("C", "2 ni nj nk", "4 (2 ni nj + ni nk + nj nk)"),
        [
            "Omokage's best scores use tensor cores and reduced precision, and many others call cuBLAS. AKOL's design rules exclude all three, so do not use these percentages as targets."
        ],
    ),
    (
        "jacobi_2d",
        "easy",
        True,
        "structured_grids/jacobi_2d",
        "jacobi-2d",
        "PolyBench/C 4.2.1 jacobi-2d (via NPBench)",
        "temporal blocking",
        ["shared-memory tiling", "ping-pong buffers"],
        "paper: Fig. 2 marks, Sec. 5.2",
        ("M", "10 T (n-2)^2", "16 T n^2"),
        [
            "One T is two sweeps: Omokage reports 1,658 sweeps for its instance, so T = 829 (derived). HPCAgent-Bench presets stop at T = 88.",
            "HPCAgent-Bench grades both A and B, so a temporally blocked solution must also produce the second-to-last sweep.",
            "Above the bound is legitimate here. Report algorithm changes (frequency-space methods) separately.",
        ],
    ),
    (
        "azimint_hist",
        "easy",
        False,
        "map_reduce/azimint_hist",
        None,
        "pyFAI azimuthal integration (via NPBench)",
        "avoiding write contention",
        ["private histograms", "reduction scheme"],
        "judgment: from the code",
        None,
        [
            "The tier is a judgment: no published agent result was found in either source.",
            "260 million points fall into 1,000 bins at XL. An AKOL bound is needed; reading both inputs once is at least 8 N bytes in FP32.",
            "The generator draws the radius uniformly, so bins fill evenly. Skewed inputs would be an AKOL addition.",
        ],
    ),
    (
        "gemver",
        "medium",
        True,
        "dense_linear_algebra/gemver",
        "gemver",
        "PolyBench/C 4.2.1 gemver (via NPBench)",
        "fusing passes over a matrix",
        ["wide loads", "fewer memory passes"],
        "judgment: from the code",
        ("M", "4 n^2", "4 n (n + 9)"),
        [
            "Omokage's bound counts one pass over A. HPCAgent-Bench also grades the updated A, so at least 8 n^2 bytes move in FP32. Do not reuse Omokage's percentages as targets."
        ],
    ),
    (
        "gramschmidt",
        "medium",
        False,
        "dense_linear_algebra/gramschmidt",
        "gramschmidt",
        "PolyBench/C 4.2.1 gramschmidt (via NPBench)",
        "blocking: panel plus trailing update",
        ["algebraic rewrite", "library call"],
        "judgment: from the code",
        ("C", "m n (2n + 3)", "2 n (4m + n + 1)"),
        [
            "HPCAgent-Bench grades the overwritten A as well as Q and R, which limits how far a library QR can replace the loop."
        ],
    ),
    (
        "deriche",
        "medium",
        True,
        "structured_grids/deriche",
        "deriche",
        "PolyBench/C 4.2.1 deriche (via NPBench)",
        "parallelizing recurrences",
        ["data layout", "transposes"],
        "judgment: from the code and the repo's Triton version",
        ("M", "32 h w", "8 h w"),
        [
            "The bound counts one read and one write of the image. Intermediate results between the row and column passes are not counted, so the practical ceiling is probably lower."
        ],
    ),
    (
        "nussinov",
        "hard",
        True,
        "dynamic_programming/nussinov",
        "nussinov",
        "PolyBench/C 4.2.1 nussinov (via NPBench)",
        "wavefront scheduling",
        ["blocking", "16-bit DPX instructions"],
        "paper: serial dependences named in Sec. 5.1, DPX in Fig. 2 and Sec. 5.2; wavefront is our judgment",
        ("C", "n^3 / 3", "4 (n^2 + 2n - 1)"),
        [
            "Integer task: the output must match exactly.",
            "16-bit arithmetic needs a fallback once scores can exceed its range.",
        ],
    ),
    (
        "trisolv",
        "hard",
        False,
        "dense_linear_algebra/trisolv",
        "trisolv",
        "PolyBench/C 4.2.1 trisolv (via NPBench)",
        "fine-grained synchronization",
        ["block inversion", "fewer launches"],
        "judgment: from the code",
        ("M", "n^2", "2 n (n + 5)"),
        [
            "The generator makes L strongly diagonally dominant, which could let an iterative method replace the solve. Omokage saw that shortcut on ludcmp (Sec. 5.4). The prompt does not mention it; check the sampler.",
            "The bound ignores the chain of n dependent steps, so it may be unreachable.",
            "Related to AKOL's earlier P7 (sparse triangular solve).",
        ],
    ),
    (
        "spgemm_hash",
        "hard",
        True,
        "sparse_linear_algebra/spgemm_hash",
        None,
        "cuBool / nsparse boolean SpGEMM (via SpBench)",
        "load balancing by row size",
        ["hash tables", "atomics", "size-dependent paths"],
        "source: described in the HPCAgent-Bench kernel file",
        None,
        [
            "An AKOL bound is needed: neither source gives one.",
            "The repo ships a CUDA reference. Its Triton version is marked 'written without a GPU. To be tested.'",
        ],
    ),
]
ROLE = {
    "_numpy.py": "kernel definition",
    ".yaml": "manifest (sizes, outputs)",
    ".py": "input generator",
    "_triton.py": "optimized Triton reference",
    "_reference.cu": "CUDA reference",
    "_reference.c": "C reference",
}

sha = lambda b: hashlib.sha256(b).hexdigest()


def git(repo, path):
    r = subprocess.run(["git", "-C", repo, "show", f"{COMMIT}:{path}"], capture_output=True)
    return r.stdout if r.returncode == 0 else None


def cells(fig):
    out = subprocess.run(
        ["pdftotext", "-bbox", fig, "-"], capture_output=True, text=True, check=True
    ).stdout
    w = [
        (float(a), float(b), float(c), float(d), html.unescape(t))
        for a, b, c, d, t in re.findall(
            r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</word>',
            out,
        )
    ]
    res = {}
    for row in [p[4] for p in P if p[4]]:
        name = next(x for x in w if x[4] == row)
        y = (name[1] + name[3]) / 2
        line = sorted(x for x in w if abs((x[1] + x[3]) / 2 - y) < 4 and x[0] > 78)
        got = {}
        for k, x in enumerate(line):
            if x[4] == "×":
                continue
            mult = k + 1 < len(line) and line[k + 1][4] == "×"
            c = (x[0] + (line[k + 1][2] if mult else x[2])) / 2
            i = min(range(28), key=lambda j: abs(XS[j] - c))
            assert abs(XS[i] - c) < 4 and i not in got and re.fullmatch(r"<1|\d+(\.\d+)?", x[4]), (
                row,
                x,
                i,
            )
            got[i] = x[4] + ("x" if mult else "%")
        res[row] = [got.get(i, "failed") for i in range(28)]
    return res


num = lambda v: 0.5 if v == "<1%" else float(v[:-1]) * (100 if v[-1] == "x" else 1)


def build(a):
    fig = pathlib.Path(a.fig2).read_bytes()
    assert sha(fig) == FIG2_SHA, "Figure 2 PDF differs from the pinned one: " + sha(fig)
    C = cells(a.fig2)
    lb = json.loads(git(a.repo, LEADERBOARD))
    res, probs = [], []
    for s in lb["scores"]:
        for k in s["per_kernel"]:
            if k["kernel"] in {p[0] for p in P}:
                res.append(
                    [
                        k["kernel"],
                        s["model"],
                        s["condition"] or "default",
                        s["setup"],
                        k["solved"],
                        round(k["speedup"], 3) if k["solved"] else "",
                    ]
                )
    res.sort()
    for i, (pid, tier, core, d, row, up, main, oth, basis, t2, notes) in enumerate(P, 1):
        files = []
        for suf, role in ROLE.items():
            path = f"{SC}/{d}/{pid}{suf}"
            b = git(a.repo, path)
            if b is not None:
                files.append(
                    dict(
                        role=role,
                        path=path,
                        sha256=sha(b),
                        url=f"https://github.com/{REPO}/blob/{COMMIT}/{path}",
                    )
                )
        assert len(files) >= 4, pid
        man = git(a.repo, f"{SC}/{d}/{pid}.yaml").decode()
        level = int(re.search(r"^level: (\d)", man, re.M)[1])
        pre = re.search(r"^  XL:\n((?:    .*\n)+)", man, re.M)[1]
        xl = dict(re.findall(r"^    (\w+): (\d+)", pre, re.M))
        omo = None
        if row:
            v = [num(c) for c in C[row] if c != "failed"]
            best = max(range(28), key=lambda j: -1 if C[row][j] == "failed" else num(C[row][j]))
            omo = dict(
                kernel=row,
                figure2_row=row,
                passed=len(v),
                models=28,
                median_passed_percent=statistics.median(v),
                best=C[row][best],
                best_model=MODELS[best],
                bound_type=t2[0],
                table2_ops=t2[1],
                table2_bytes=t2[2],
                dtype="INT32" if pid == "nussinov" else "FP32",
            )
        mine = [r for r in res if r[0] == pid]
        ok = [r[5] for r in mine if r[4]]
        probs.append(
            dict(
                id=f"OH{i}",
                name=pid,
                tier=tier,
                core_six=core,
                upstream=up,
                technique=dict(main=main, also=oth, basis=basis),
                hpcagent_bench=dict(
                    selector=pid,
                    folder=f"{SC}/{d}",
                    level=level,
                    xl_sizes={k: int(x) for k, x in xl.items()},
                    files=files,
                    results=dict(
                        runs=len(mine), solved=len(ok), min_speedup=min(ok), max_speedup=max(ok)
                    )
                    if mine
                    else None,
                ),
                omokage=omo,
                notes=notes,
            )
        )
    doc = dict(
        sources=dict(
            hpcagent_bench=dict(
                repo=f"https://github.com/{REPO}",
                commit=COMMIT,
                license="GPL-3.0",
                paper="arXiv:2610.20673",
                results_file=LEADERBOARD,
            ),
            omokage=dict(paper="arXiv:2611.39217v1", public_code=None, figure2_pdf_sha256=FIG2_SHA),
        ),
        problems=probs,
    )
    (HERE / "problems.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    for f, head, rows in (
        (
            "omokage_cells.csv",
            ["kernel", "model", "attainment"],
            [[r, m, c] for r in C for m, c in zip(MODELS, C[r])],
        ),
        (
            "hpcagent_results.csv",
            ["kernel", "model", "condition", "setup", "solved", "speedup_vs_cpu"],
            res,
        ),
    ):
        with open(HERE / f, "w", newline="") as h:
            csv.writer(h, lineterminator="\n").writerows([head] + rows)
    L = ["<!-- Generated by build.py. Do not edit. -->", "# Problem cards", ""]
    for p in probs:
        h, o, t = p["hpcagent_bench"], p["omokage"], p["technique"]
        L += [
            f"## {p['id']}. `{p['name']}` ({p['tier']}{', core six' if p['core_six'] else ''})",
            "",
            f"- **Main technique:** {t['main']}. Also: {', '.join(t['also'])}. *Basis: {t['basis']}.*",
            f"- **Upstream:** {p['upstream']}",
            f"- **HPCAgent-Bench:** selector `{h['selector']}`, level {h['level']}, largest preset "
            + ", ".join(f"{k}={v:,}" for k, v in h["xl_sizes"].items()),
        ]
        r = h["results"]
        L.append(
            f"  - Results: {r['solved']}/{r['runs']} runs solved, {r['min_speedup']:.2f}x to {r['max_speedup']:.2f}x over the CPU baseline"
            if r
            else "  - Results: none in the public leaderboard file"
        )
        L += [f"  - [{f['role']}]({f['url']}) `sha256:{f['sha256'][:12]}`" for f in h["files"]]
        if o:
            L += [
                f"- **Omokage:** `{o['kernel']}`, {o['dtype']}, {'compute' if o['bound_type'] == 'C' else 'memory'}-bound",
                f"  - Figure 2: {o['passed']}/28 passed, median {o['median_passed_percent']:g}%, best {o['best']} ({o['best_model']})",
                f"  - Table 2: ops `{o['table2_ops']}`, bytes `{o['table2_bytes']}`",
            ]
        else:
            L.append("- **Omokage:** not in its problem set")
        L += ["- **Notes:**"] + [f"  - {n}" for n in p["notes"]] + [""]
    (HERE / "PROBLEMS.md").write_text("\n".join(L))
    for p in probs:
        print(
            p["id"],
            p["name"],
            p["omokage"]
            and (
                p["omokage"]["passed"],
                p["omokage"]["median_passed_percent"],
                p["omokage"]["best"],
                p["omokage"]["best_model"],
            ),
            p["hpcagent_bench"]["results"],
            len(p["hpcagent_bench"]["files"]),
        )


def verify():
    bad = n = 0
    for p in json.loads((HERE / "problems.json").read_text())["problems"]:
        for f in p["hpcagent_bench"]["files"]:
            b = urllib.request.urlopen(
                f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{f['path']}", timeout=60
            ).read()
            n += 1
            if sha(b) != f["sha256"]:
                bad += 1
                print("MISMATCH", f["path"])
    print(f"{n - bad}/{n} files match")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo")
    ap.add_argument("--fig2")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify:
        sys.exit(bool(verify()))
    if not (a.repo and a.fig2):
        ap.error("--repo and --fig2 are required to build")
    build(a)
