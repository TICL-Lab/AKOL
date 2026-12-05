#!/usr/bin/env python3
"""Language probe runner: one-shot GPU kernels in CUDA C++, Triton and CUDA.jl
on AKOL tasks P6 (deposition) and P7 (chained sparse triangular solves).

  python runner.py prepare [--tasks p6,p7] [--small]   build cases + references (CPU, numpy only)
  python runner.py compile [--tasks ...]                nvcc every .cu, import every Triton file,
                                                        include every Julia file (no GPU needed)
  python runner.py run [--tasks ...] [--langs cuda,triton,julia] [--dry]
                                                        run, check, time; results.jsonl + summary

Per (task, language) ONE child process runs all kernels of that language
(child_py.py for CUDA C++ / Triton / numpy-dry, child.jl for Julia), with the
inputs uploaded once. Crash isolation: the child logs "start"/"done" per
kernel; if it dies (crash, sticky CUDA error) or a kernel exceeds its time
limit, the parent kills it, records the kernel as crash/timeout and starts a
new child for the remaining kernels.

Correctness: every case (the timed regimes, the task's hidden small cases and
large cases) with the task's oracle rule, plus the output of the last timed
repetition of each regime. Timing: per regime, `warm` warmup calls of each,
then `reps` repetitions of (candidate, starter) in alternating order; whole
call wall time (device sync + perf_counter / time_ns) and CUDA-event time.
"""

import argparse
import concurrent.futures as cf
import importlib
import json
import math
import os
import pickle
import re
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
EXT = {".cu": "cuda", ".py": "triton", ".jl": "julia"}
LANG_EXT = {"cuda": ".cu", "triton": ".py", "julia": ".jl", "numpy": ".py"}


def task_mod(t):
    return importlib.import_module(f"tasks.{t}.task")


def work_dir(args, t):
    return os.path.join(args.work, t)


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ------------------------------------------------------------------ prepare

def _build_one(t, i, case, cdir):
    T = task_mod(t)
    t0 = time.perf_counter()
    inputs, scalars, outputs, checkdata = T.build(case, 1000 + i)
    os.makedirs(cdir, exist_ok=True)
    arrays = {}
    for name, arr in inputs.items():
        a = np.ascontiguousarray(arr, dtype=T.DTYPES[name])
        a.tofile(os.path.join(cdir, name + ".bin"))
        arrays[name] = int(a.size)
    with open(os.path.join(cdir, "check.pkl"), "wb") as f:
        pickle.dump(checkdata, f, protocol=4)
    return {"name": case["name"], "timed": bool(case["timed"]), "repeat": bool(case.get("repeat", False)),
            "sizes": case["sizes"], "scalars": scalars, "inputs": arrays, "outputs": outputs,
            "build_s": round(time.perf_counter() - t0, 2)}


def prepare(args):
    for t in args.tasks:
        T = task_mod(t)
        wd = work_dir(args, t)
        shutil.rmtree(os.path.join(wd, "cases"), ignore_errors=True)
        cases = T.case_list(small=args.small)
        t0 = time.perf_counter()
        # ~2.3 GB peak per P6 case at full size: 2 workers by default (LP_PREP_WORKERS).
        workers = int(os.environ.get("LP_PREP_WORKERS", "2"))
        with cf.ProcessPoolExecutor(max_workers=max(1, min(workers, os.cpu_count() or 1))) as ex:
            futs = [ex.submit(_build_one, t, i, c, os.path.join(wd, "cases", c["name"])) for i, c in enumerate(cases)]
            man = [f.result() for f in futs]
        for m in man:
            log(f"{t} case {m['name']:9s} timed={int(m['timed'])} {m['scalars']} built in {m['build_s']} s")
        with open(os.path.join(wd, "manifest.json"), "w") as f:
            json.dump({"task": t, "args": T.ARGS, "dtypes": T.DTYPES, "func": T.FUNC, "cases": man}, f, indent=1)
        # Plain-text manifest for the Julia child (no JSON package needed there).
        with open(os.path.join(wd, "manifest.txt"), "w") as f:
            f.write("func " + T.FUNC["julia"] + "\n")
            f.write("args " + " ".join(f"{k}:{n}" for k, n in T.ARGS) + "\n")
            for m in man:
                f.write(f"case {m['name']} {int(m['timed'])} {int(m['repeat'])}\n")
                for k, v in m["scalars"].items():
                    f.write(f"scalar {k} {int(v)}\n")
                for k, v in m["inputs"].items():
                    f.write(f"input {k} {T.DTYPES[k]} {v}\n")
                for k, v in m["outputs"].items():
                    f.write(f"output {k} {T.DTYPES[k]} {v}\n")
        log(f"{t}: {len(man)} cases prepared in {time.perf_counter() - t0:.1f} s (wall)")


# ------------------------------------------------------------------ kernels

def discover(args, t):
    """[(kid, lang, path, model, rep)], starters first; --only filters by regex
    (the starters are always kept: they are the baselines)."""
    out = _discover(args, t)
    if args.only:
        rx = re.compile(args.only)
        out = [k for k in out if k[3] == "starter" or rx.search(k[0])]
    return out


def _discover(args, t):
    out = []
    if args.dry:   # stand-ins: numpy (.py, run by child_py.py) and plain Julia (.jl, child.jl in CPU mode)
        d = os.path.join(HERE, "dry", t)
        files = sorted(os.listdir(d))
        files.sort(key=lambda f: not f.startswith("starter"))
        for lang, ext in (("numpy", ".py"), ("julia", ".jl")):
            if lang in args.langs:
                for f in files:
                    if f.endswith(ext):
                        stem = f[:-len(ext)]
                        out.append((f"{t}/{stem}", lang, os.path.join(d, f)) + _model_rep(stem))
        return out
    for lang in args.langs:
        p = os.path.join(HERE, "starters", f"{t}_{lang}{LANG_EXT[lang]}")
        out.append((f"{t}/starter_{lang}", lang, p, "starter", 0))
    kd = os.path.join(HERE, "kernels", t)
    found = []
    if os.path.isdir(kd):
        for f in sorted(os.listdir(kd)):
            stem, ext = os.path.splitext(f)
            if ext in EXT and EXT[ext] in args.langs and not f.startswith("."):
                found.append((f"{t}/{stem}", EXT[ext], os.path.join(kd, f)) + _model_rep(stem))
    # rep-major order (rep 1 of every model, then rep 2, ...): if the time
    # budget runs out, the highest reps of all models are skipped evenly.
    found.sort(key=lambda k: (k[4], k[3], k[0]))
    return out + found


def _model_rep(stem):
    parts = stem.split("_")
    if parts[0] == "starter":
        return ("starter", 0)
    try:
        return (parts[0], int(parts[-1]))
    except ValueError:
        return (parts[0], 0)


NVCC = ["nvcc", "-O3", "-arch=sm_75", "-std=c++17", "-shared", "-Xcompiler", "-fPIC"]


def nvcc_one(src, so, timeout=180):
    t0 = time.perf_counter()
    try:
        r = subprocess.run(NVCC + ["-o", so, src], capture_output=True, text=True, timeout=timeout)
        ok, msg = r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    except subprocess.TimeoutExpired:
        ok, msg = False, "nvcc timeout"
    except FileNotFoundError:
        ok, msg = False, "nvcc not found"
    return ok, msg, round(time.perf_counter() - t0, 2)


def compile_cuda(kernels, outdir):
    """Compile every .cu in parallel; returns {kid: (ok, msg, seconds, so)}."""
    os.makedirs(outdir, exist_ok=True)
    res = {}
    with cf.ThreadPoolExecutor(max_workers=max(1, min(8, os.cpu_count() or 1))) as ex:
        futs = {}
        for kid, lang, path, *_ in kernels:
            if lang == "cuda":
                so = os.path.join(outdir, kid.replace("/", "__") + ".so")
                futs[ex.submit(nvcc_one, path, so)] = (kid, so)
        for f in cf.as_completed(futs):
            kid, so = futs[f]
            ok, msg, s = f.result()
            res[kid] = (ok, msg, s, so)
    return res


# ------------------------------------------------------------------ child management

def julia_cmd():
    jl = os.environ.get("JULIA") or shutil.which("julia") or os.path.expanduser("~/.juliaup/bin/julia")
    proj = os.environ.get("JULIA_PROJECT", os.path.expanduser("~/jlenv"))
    return [jl, f"--project={proj}", "-O3", os.path.join(HERE, "child.jl")]


def run_group(args, t, lang, items, base_path, outdir):
    """Run `items` [(kid, path)] in as few child processes as possible.
    Returns {kid: status} for kernels that did not finish normally."""
    os.makedirs(outdir, exist_ok=True)
    status = {}
    todo = list(items)
    limit = args.kernel_timeout_julia if lang == "julia" else args.kernel_timeout
    deadline = min(args.deadline, getattr(args, "group_deadline", args.deadline))
    while todo:
        if time.time() > deadline and todo[0][0] != items[0][0]:
            for kid, _ in todo:
                status[kid] = "skipped_budget"
            log(f"budget exhausted: skipped {len(todo)} {t}/{lang} kernels")
            break
        listfile = os.path.join(outdir, "todo.txt")
        with open(listfile, "w") as f:
            for kid, path in todo:
                f.write(f"{kid}\t{path}\n")
        prog = os.path.join(outdir, "progress.txt")
        open(prog, "w").close()
        common = ["--task", t, "--lang", lang, "--work", work_dir(args, t), "--base", base_path,
                  "--kernels", listfile, "--out", outdir, "--progress", prog,
                  "--warm", str(args.warm), "--reps", str(args.reps)]
        if args.case_filter and lang != "julia":
            common += ["--case-filter", args.case_filter]
        if lang == "julia":
            cmd = julia_cmd() + common
        else:
            cmd = [sys.executable, os.path.join(HERE, "child_py.py")] + common
        logf = open(os.path.join(outdir, "child.log"), "a")
        logf.write(f"\n===== child start {time.ctime()} ({len(todo)} kernels)\n")
        logf.flush()
        env = dict(os.environ, LANGPROBE_JL_CPU="1") if args.dry else None
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=outdir, env=env)
        startup_limit = args.startup_timeout * (1.5 if lang == "julia" else 1.0)   # CUDA.jl load + JIT
        t_launch = time.time()
        current, t_cur, finished = None, None, set()
        while True:
            rc = proc.poll()
            lines = open(prog).read().splitlines()
            started = [l.split("\t")[1] for l in lines if l.startswith("start\t")]
            finished = {l.split("\t")[1] for l in lines if l.startswith("done\t")}
            current_new = started[-1] if started and started[-1] not in finished else None
            if current_new != current:
                if current is None and started and len(started) == 1:
                    log(f"{t}/{lang}: child ready after {time.time() - t_launch:.0f} s (start-up, inputs, starter JIT)")
                current, t_cur = current_new, time.time()
            if rc is not None:
                break
            now = time.time()
            if current is not None and now - t_cur > limit:
                proc.kill(); proc.wait()
                status[current] = "timeout"
                log(f"{current}: timeout after {limit} s, child killed")
                break
            if not started and now - t_launch > startup_limit:
                proc.kill(); proc.wait()
                log(f"{t}/{lang}: child startup exceeded {startup_limit} s; giving up on this group")
                for kid, _ in todo:
                    status[kid] = "child_startup_failed"
                todo = []
                break
            if now > deadline and items[0][0] in finished:
                # Budget over (never before the starter, which every child needs, is done;
                # child startup is bounded by --startup-timeout instead): a kernel started
                # before the deadline may finish (up to 60 s more); anything else is
                # stopped now, and the rest is skipped below.
                if current is None or t_cur > deadline or now > deadline + 60:
                    proc.kill(); proc.wait()
                    if current is not None:
                        status[current] = "skipped_budget" if t_cur > deadline else "killed_budget"
                    break
            time.sleep(0.2)
        logf.close()
        if not todo:
            break
        lines = open(prog).read().splitlines()
        started = [l.split("\t")[1] for l in lines if l.startswith("start\t")]
        finished = {l.split("\t")[1] for l in lines if l.startswith("done\t")}
        fatal = [l for l in lines if l.startswith("fatal\t")]
        if fatal:
            log(f"{t}/{lang}: child fatal: {fatal[-1]}")
            for kid, _ in todo:
                if kid not in finished:
                    status.setdefault(kid, "base_failed")
            break
        if started and started[-1] not in finished and started[-1] not in status:
            status[started[-1]] = "crash"
            log(f"{started[-1]}: child died during this kernel (exit {proc.returncode}); restarting for the rest")
        if not started and proc.returncode not in (0, None):
            log(f"{t}/{lang}: child exited {proc.returncode} before the first kernel; see {outdir}/child.log")
            for kid, _ in todo:
                status[kid] = "child_failed"
            break
        seen = set(started)
        todo = [(k, p) for k, p in todo if k not in seen]
        starter = items[0][0]
        if status.get(starter) in ("timeout", "crash"):
            # The starter is also the baseline every child loads first: without it nothing can be timed.
            log(f"{starter}: the starter itself failed ({status[starter]}); skipping the rest of {t}/{lang}")
            for kid, _ in todo:
                status[kid] = "base_failed"
            break
    return status


# ------------------------------------------------------------------ checking and results

def read_out(outdir, kid, case, tag, outputs, dtypes):
    d = os.path.join(outdir, kid.split("/", 1)[1])
    got = {}
    for name, n in outputs.items():
        p = os.path.join(d, f"{case}.{tag}.{name}.bin")
        if not os.path.exists(p):
            return None
        a = np.fromfile(p, dtype=dtypes[name])
        if a.size != n:
            return None
        got[name] = a
    return got


def med(v):
    return statistics.median(v) if v else None


def evaluate(args, t, kernels, statuses, compile_info, outdirs):
    """One result row per (kernel, case)."""
    T = task_mod(t)
    wd = work_dir(args, t)
    man = json.load(open(os.path.join(wd, "manifest.json")))
    checks = {}
    timing = {}
    errors = {}
    for lang, od in outdirs.items():
        p = os.path.join(od, "timing.jsonl")
        if os.path.exists(p):
            for line in open(p):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                timing[(r["kernel"], r["case"])] = r
        p = os.path.join(od, "progress.txt")
        if os.path.exists(p):
            for line in open(p):
                if line.startswith("error\t"):
                    parts = line.rstrip("\n").split("\t", 2)
                    errors[parts[1]] = parts[2] if len(parts) > 2 else ""
    rows = []
    for kid, lang, path, model, rep in kernels:
        od = outdirs[lang]
        st = statuses.get(kid, "ok")
        ci = compile_info.get(kid)
        prefixes = [p for p in args.case_filter.split(",") if p]
        for c in man["cases"]:
            cname = c["name"]
            if prefixes and not any(cname.startswith(p) for p in prefixes):
                continue
            if cname not in checks:
                with open(os.path.join(wd, "cases", cname, "check.pkl"), "rb") as f:
                    checks[cname] = pickle.load(f)
            row = {"task": t, "kernel": kid, "model": model, "lang": lang, "rep": rep, "case": cname,
                   "timed": c["timed"], "sizes": c["scalars"], "status": st}
            if ci is not None:
                row["compile_ok"], row["compile_s"] = ci[0], ci[2]
                if not ci[0]:
                    row["status"] = "compile_error"
                    row["compile_log_tail"] = ci[1][-600:]
            if kid in errors:
                row["error"] = errors[kid][-600:]
                if row["status"] == "ok":
                    row["status"] = "error"
            verdicts = []
            for tag in ["check"] + (["repeat"] if c["repeat"] else []) + (["timed"] if c["timed"] else []):
                got = read_out(od, kid, cname, tag, c["outputs"], man["dtypes"])
                if got is None:
                    verdicts.append((tag, False, {"missing_output": True}))
                    continue
                try:
                    ok, det = T.check(checks[cname], got)
                except Exception as e:   # malformed output
                    ok, det = False, {"check_exception": repr(e)[:300]}
                verdicts.append((tag, bool(ok), {k: v for k, v in det.items() if k != "rule"}))
            row["correct"] = all(v[1] for v in verdicts)
            row["checks"] = {tag: dict(ok=ok, **det) for tag, ok, det in verdicts}
            tr = timing.get((kid, cname))
            if tr:
                cw, bw = tr["cand_wall_ms"], tr["base_wall_ms"]
                row["cand_wall_ms"], row["base_wall_ms"] = med(cw), med(bw)
                row["cand_event_ms"], row["base_event_ms"] = med(tr.get("cand_event_ms") or []), med(tr.get("base_event_ms") or [])
                row["speedup_vs_lang_starter"] = row["base_wall_ms"] / row["cand_wall_ms"] if row["cand_wall_ms"] else None
                pairs = [b / a for a, b in zip(cw, bw) if a > 0]
                row["paired_ratio_median"] = med(pairs)
                row["reps"] = len(cw)
                row["cand_wall_ms_all"], row["base_wall_ms_all"] = cw, bw
            rows.append(row)
    return rows


def add_cross_language(rows, t):
    """Absolute comparison across languages: the CUDA C++ starter's time per
    case (the base times measured in its own A/A run)."""
    cuda_ref = {r["case"]: r.get("base_wall_ms") for r in rows if r["kernel"] == f"{t}/starter_cuda" and r.get("base_wall_ms")}
    for r in rows:
        ref = cuda_ref.get(r["case"])
        if ref and r.get("cand_wall_ms"):
            r["cuda_starter_ms"] = ref
            r["speedup_vs_cuda_starter"] = ref / r["cand_wall_ms"]


def geomean(v):
    v = [x for x in v if x and x > 0]
    return math.exp(sum(map(math.log, v)) / len(v)) if v else None


def summary(rows, t, regimes):
    by = {}
    for r in rows:
        by.setdefault(r["kernel"], []).append(r)
    head = f"{'kernel':34s} {'status':14s} {'okcases':7s} " + " ".join(f"{g[:8]:>8s}" for g in regimes) + "  geomean      min | vsCUDAstarter geomean"
    print(f"\n=== {t}: speedup vs the same language's starter (wall time, ratio of medians) ===")
    print(head)
    for kid, rs in by.items():
        timed = {r["case"]: r for r in rs if r["timed"]}
        allok = all(r["correct"] for r in rs)
        st = rs[0]["status"]
        sp = [timed.get(g, {}).get("speedup_vs_lang_starter") for g in regimes]
        sc = [timed.get(g, {}).get("speedup_vs_cuda_starter") for g in regimes]
        gm = geomean(sp) if sp and allok and all(sp) else None
        mn = min(sp) if sp and allok and all(sp) else None
        gc = geomean(sc) if sc and allok and all(sc) else None
        cell = lambda x: f"{x:8.2f}" if x else f"{'-':>8s}"
        nok = f"{sum(r['correct'] for r in rs)}/{len(rs)}"
        print(f"{kid:34s} {st:14s} {nok:7s} " + " ".join(cell(x) for x in sp) + f" {cell(gm)} {cell(mn)} | {cell(gc)}")
    print(f"\n=== {t}: absolute candidate wall time per call, ms (median) ===")
    print(f"{'kernel':34s} " + " ".join(f"{g[:9]:>9s}" for g in regimes))
    for kid, rs in by.items():
        timed = {r["case"]: r for r in rs if r["timed"]}
        print(f"{kid:34s} " + " ".join(f"{timed[g]['cand_wall_ms']:9.3f}" if g in timed and timed[g].get("cand_wall_ms") else f"{'-':>9s}" for g in regimes))
    bad = [(r["kernel"], r["case"]) for r in rs_all(by) if not r["correct"]]
    if bad:
        print(f"\nfailed (kernel, case) on {t}: {len(bad)}; first: {bad[:8]}")


def rs_all(by):
    for rs in by.values():
        yield from rs


def run(args):
    args.deadline = time.time() + args.budget_s
    allrows = []
    res_path = os.path.join(args.work, args.results)
    open(res_path, "w").close()
    # Groups to run: --groups "p6/julia,p7/cuda,..." (default: every task x language).
    wanted = None
    if args.groups:
        wanted = {tuple(g.split("/")) for g in args.groups.split(",") if g}
        args.tasks = [t for t in args.tasks if any(w[0] == t for w in wanted)]
    order = ["cuda", "triton", "julia", "numpy"]
    plan = {}
    for t in args.tasks:
        ks = discover(args, t)
        ks = [k for k in ks if wanted is None or (t, k[1]) in wanted]
        plan[t] = ks
    # Budget shares by expected cost per group: kernels x per-kernel weight
    # (JIT makes Triton and Julia kernels dearer) + child start-up (CUDA.jl
    # loads in ~1 min). Time a group does not use passes on to later groups.
    per_k = {"cuda": 1.0, "triton": 1.5, "julia": 2.5, "numpy": 1.0}
    start = {"cuda": 1.0, "triton": 2.0, "julia": 8.0, "numpy": 1.0}
    weights = [(t, l, sum(1 for k in plan[t] if k[1] == l) * per_k[l] + start[l])
               for t in args.tasks for l in order if any(k[1] == l for k in plan[t])]
    log("groups: " + ", ".join(f"{t}/{l} ({sum(1 for k in plan[t] if k[1] == l)} kernels)" for t, l, _ in weights))
    for t in args.tasks:
        T = task_mod(t)
        kernels = plan[t]
        log(f"{t}: {len(kernels)} kernels: " + ", ".join(k[0].split('/')[1] for k in kernels))
        compile_info = {}
        langs = sorted({k[1] for k in kernels}, key=lambda l: order.index(l))
        if "cuda" in langs:
            t0 = time.perf_counter()
            compile_info = compile_cuda(kernels, os.path.join(args.work, "so"))
            log(f"{t}: nvcc {len(compile_info)} files in {time.perf_counter() - t0:.1f} s; "
                f"failed: {[k for k, v in compile_info.items() if not v[0]]}")
        statuses, rows = {}, []
        for li, lang in enumerate(langs):
            # Fair share of the remaining budget for this (task, language) group;
            # time a group does not use passes on to the later ones.
            gi = next(q for q, (tt, ll, _) in enumerate(weights) if (tt, ll) == (t, lang))
            share = weights[gi][2] / sum(w for _, _, w in weights[gi:])
            args.group_deadline = time.time() + max(0.0, args.deadline - time.time()) * share
            od = os.path.join(work_dir(args, t), "out", lang)
            shutil.rmtree(od, ignore_errors=True)
            group = [k for k in kernels if k[1] == lang]
            base = group[0]
            assert base[3] == "starter", f"no starter for {t}/{lang}"
            items = []
            for kid, _, path, *_ in group:
                if lang == "cuda":
                    ok, _, _, so = compile_info[kid]
                    if ok:
                        items.append((kid, so))
                else:
                    items.append((kid, path))
            base_path = compile_info[base[0]][3] if lang == "cuda" else base[2]
            if lang == "cuda" and not compile_info[base[0]][0]:
                log(f"{t}: CUDA starter failed to compile; skipping CUDA group")
                for kid, *_ in group:
                    statuses[kid] = "base_failed"
            else:
                t0 = time.perf_counter()
                statuses.update(run_group(args, t, lang, items, base_path, od))
                log(f"{t}/{lang}: {len(items)} kernels in {time.perf_counter() - t0:.1f} s")
            # Check this language's outputs now, then delete them (P6 writes
            # ~0.25 GB of outputs per kernel).
            rows += evaluate(args, t, group, statuses, compile_info, {lang: od})
            if not args.keep_outputs:
                for root, _, files in os.walk(od):
                    for fn in files:
                        if fn.endswith(".bin"):
                            os.remove(os.path.join(root, fn))
        add_cross_language(rows, t)
        with open(res_path, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        regimes = [c["name"] for c in json.load(open(os.path.join(work_dir(args, t), "manifest.json")))["cases"]
                   if c["timed"] and (not args.case_filter or any(c["name"].startswith(p) for p in args.case_filter.split(",")))]
        summary(rows, t, regimes)
        allrows += rows
    log(f"wrote {len(allrows)} rows to {res_path}")


def compile_only(args):
    """No GPU needed: nvcc every .cu, import every Triton file, include every
    Julia file. Prints one line per file."""
    ok_all = True
    for t in args.tasks:
        kernels = discover(args, t)
        ci = compile_cuda(kernels, os.path.join(args.work, "so"))
        for kid, (ok, msg, s, so) in sorted(ci.items()):
            print(f"nvcc  {kid:34s} {'OK' if ok else 'FAIL'} {s}s" + ("" if ok else "\n" + msg[-1500:]))
            ok_all &= ok
        for kid, lang, path, *_ in kernels:
            if lang == "triton":
                r = subprocess.run([sys.executable, "-c",
                                    "import importlib.util,sys;s=importlib.util.spec_from_file_location('k',sys.argv[1]);"
                                    "m=importlib.util.module_from_spec(s);s.loader.exec_module(m);"
                                    f"assert callable(getattr(m,{task_mod(t).FUNC['triton']!r}))", path],
                                   capture_output=True, text=True, timeout=300)
                print(f"import {kid:33s} {'OK' if r.returncode == 0 else 'FAIL'}" + ("" if r.returncode == 0 else "\n" + r.stderr[-1500:]))
                ok_all &= r.returncode == 0
        jl = [(kid, path) for kid, lang, path, *_ in kernels if lang == "julia"]
        if jl:
            lf = os.path.join(args.work, f"{t}_julia_load.txt")
            os.makedirs(args.work, exist_ok=True)
            with open(lf, "w") as f:
                for kid, path in jl:
                    f.write(f"{kid}\t{path}\n")
            t0 = time.perf_counter()
            r = subprocess.run(julia_cmd() + ["--load-only", "--func", task_mod(t).FUNC["julia"], "--kernels", lf], capture_output=True, text=True, timeout=900)
            print(r.stdout[-4000:] + r.stderr[-3000:])
            print(f"julia load {t}: exit {r.returncode} in {time.perf_counter() - t0:.1f} s")
            ok_all &= r.returncode == 0
    print("COMPILE_ALL_OK" if ok_all else "COMPILE_SOME_FAILED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "compile", "run"])
    ap.add_argument("--tasks", default="p6,p7")
    ap.add_argument("--langs", default="cuda,triton,julia")
    ap.add_argument("--work", default=os.path.join(HERE, "work"))
    ap.add_argument("--small", action="store_true", help="prepare: small sizes (dry runs)")
    ap.add_argument("--dry", action="store_true", help="run the CPU stand-in kernels in dry/ (no GPU); "
                    "--langs numpy (default) and/or julia (child.jl with LANGPROBE_JL_CPU=1)")
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--kernel-timeout", type=float, default=90.0, help="s per CUDA/Triton kernel (all cases)")
    ap.add_argument("--kernel-timeout-julia", type=float, default=150.0, help="s per Julia kernel incl. JIT")
    ap.add_argument("--startup-timeout", type=float, default=240.0, help="s for a child to load inputs and the starter")
    ap.add_argument("--budget-s", type=float, default=1e9, help="stop starting kernels after this many s")
    ap.add_argument("--results", default="results.jsonl")
    ap.add_argument("--keep-outputs", action="store_true")
    ap.add_argument("--groups", default="", help="comma-separated task/lang groups to run, e.g. p6/julia,p7/cuda")
    ap.add_argument("--only", default="", help="regex on kernel ids (task/stem); starters always run")
    ap.add_argument("--case-filter", default="", help="CUDA/Triton/numpy children: only cases whose names start "
                    "with one of these comma-separated prefixes (e.g. hidden, for the Triton interpreter check)")
    args = ap.parse_args()
    args.tasks = [t for t in args.tasks.split(",") if t]
    if args.dry and args.langs == "cuda,triton,julia":
        args.langs = "numpy"
    args.langs = [l for l in args.langs.split(",") if l]
    {"prepare": prepare, "compile": compile_only, "run": run}[args.cmd](args)


if __name__ == "__main__":
    main()
