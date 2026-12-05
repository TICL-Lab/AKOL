#!/usr/bin/env python3
"""Child process for CUDA C++ (ctypes .so), Triton and numpy-dry kernels.
Loads every case of one task onto the device once, then for each kernel in
the list: correctness calls on every case (outputs saved for the parent's
check), then interleaved timing against the starter on the timed cases.
Progress lines ("start", "done", "error", "fatal") let the parent resume
after a crash. Started by runner.py; not meant to be run by hand."""

import argparse
import ctypes
import importlib.util
import json
import os
import sys
import time
import traceback

import numpy as np

ap = argparse.ArgumentParser()
for a in ("--task", "--lang", "--work", "--base", "--kernels", "--out", "--progress"):
    ap.add_argument(a, required=True)
ap.add_argument("--warm", type=int, default=3)
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--case-filter", default="", help="comma-separated name prefixes; only these cases")
A = ap.parse_args()

man = json.load(open(os.path.join(A.work, "manifest.json")))
FUNC = man["func"][A.lang]
ARGS = man["args"]
DT = man["dtypes"]
TORCH = A.lang in ("cuda", "triton")
# TRITON_INTERPRET=1: Triton's CPU interpreter (programs run one after
# another on CPU tensors); used by job.sh's cpu mode on the hidden cases.
INTERP = A.lang == "triton" and os.environ.get("TRITON_INTERPRET") == "1"
GPU = TORCH and not INTERP

if TORCH:
    import torch
    dev = torch.device("cpu" if INTERP else "cuda")
    TDT = {"int32": torch.int32, "int64": torch.int64, "float64": torch.float64}


def sync():
    if GPU:
        torch.cuda.synchronize()


def progress(kind, kid, msg=""):
    with open(A.progress, "a") as f:
        f.write(f"{kind}\t{kid}\t{msg}\n" if msg else f"{kind}\t{kid}\n")
        f.flush()
        os.fsync(f.fileno())


def mem_avail():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return f"host MemAvailable {int(line.split()[1]) // 1024} MiB"
    except OSError:
        pass
    return "host MemAvailable n/a"


print(f"[child {A.lang}] start; {mem_avail()}", flush=True)
# ---- cases (inputs on the device once, host copies dropped; outputs allocated per case)
cases = []
t0 = time.perf_counter()
prefixes = [p for p in A.case_filter.split(",") if p]
for c in man["cases"]:
    if prefixes and not any(c["name"].startswith(p) for p in prefixes):
        continue
    d = os.path.join(A.work, "cases", c["name"])
    ins = {}
    for name, n in c["inputs"].items():
        a = np.fromfile(os.path.join(d, name + ".bin"), dtype=DT[name])
        assert a.size == n, (c["name"], name)
        ins[name] = torch.from_numpy(a).to(dev) if TORCH else a
    outs = {name: (torch.empty(n, dtype=TDT[DT[name]], device=dev) if TORCH else np.empty(n, dtype=DT[name]))
            for name, n in c["outputs"].items()}
    cases.append((c, ins, outs))
sync()
print(f"[child {A.lang}] {len(cases)} cases loaded in {time.perf_counter() - t0:.1f} s; {mem_avail()}", flush=True)


def load(path, tag):
    if A.lang == "cuda":
        lib = ctypes.CDLL(path)
        f = getattr(lib, FUNC)
        f.restype = None
        f.argtypes = [ctypes.c_longlong if k == "scalar" else ctypes.c_void_p for k, _ in ARGS]

        def call(c, ins, outs):
            f(*[ctypes.c_longlong(int(c["scalars"][n])) if k == "scalar" else
                ctypes.c_void_p((ins if k == "in" else outs)[n].data_ptr()) for k, n in ARGS])
        return call
    spec = importlib.util.spec_from_file_location(f"kmod_{tag}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    f = getattr(mod, FUNC)

    def call(c, ins, outs):
        f(*[int(c["scalars"][n]) if k == "scalar" else (ins if k == "in" else outs)[n] for k, n in ARGS])
    return call


def poison(outs):
    for o in outs.values():
        if o.dtype in ((torch.float64,) if TORCH else (np.float64,)):
            o.fill_(float("nan")) if TORCH else o.fill(np.nan)
        else:
            o.fill_(-1) if TORCH else o.fill(-1)


def save(outs, kdir, cname, tag):
    for name, o in outs.items():
        (o.cpu().numpy() if TORCH else o).tofile(os.path.join(kdir, f"{cname}.{tag}.{name}.bin"))


def timed_call(fn, c, ins, outs):
    poison(outs)
    sync()
    if GPU:
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        e0.record()
        fn(c, ins, outs)
        e1.record()
        sync()
        t1 = time.perf_counter()
        return (t1 - t0) * 1e3, e0.elapsed_time(e1)
    t0 = time.perf_counter()
    fn(c, ins, outs)
    return (time.perf_counter() - t0) * 1e3, None


def context_alive():
    if not GPU:
        return True
    try:
        x = torch.ones(4, device=dev)
        torch.cuda.synchronize()
        return float(x.sum().item()) == 4.0
    except Exception:
        return False


try:
    base = load(A.base, "base")
    for c, ins, outs in cases:   # untimed: compile the starter (JIT) before any timing
        if c["timed"]:
            base(c, ins, outs)
    sync()
except Exception:
    progress("fatal", "base", traceback.format_exc()[-1500:].replace("\n", " | "))
    sys.exit(4)

timing_path = os.path.join(A.out, "timing.jsonl")
for line in open(A.kernels):
    kid, path = line.rstrip("\n").split("\t")
    progress("start", kid)
    kdir = os.path.join(A.out, kid.split("/", 1)[1])
    os.makedirs(kdir, exist_ok=True)
    try:
        t0 = time.perf_counter()
        fn = load(path, kid.replace("/", "_"))
        for c, ins, outs in cases:
            # correctness call (the first call also pays Triton's JIT)
            poison(outs); sync()
            fn(c, ins, outs); sync()
            save(outs, kdir, c["name"], "check")
            if c.get("repeat"):
                poison(outs); sync()
                fn(c, ins, outs); sync()
                save(outs, kdir, c["name"], "repeat")
        t_check = time.perf_counter() - t0
        for c, ins, outs in cases:
            if not c["timed"]:
                continue
            for _ in range(A.warm):
                timed_call(fn, c, ins, outs)
                timed_call(base, c, ins, outs)
            cw, bw, ce, be = [], [], [], []
            for r in range(A.reps):
                order = ("c", "b") if r % 2 == 0 else ("b", "c")
                for who in order:
                    w, e = timed_call(fn if who == "c" else base, c, ins, outs)
                    (cw if who == "c" else bw).append(w)
                    if e is not None:
                        (ce if who == "c" else be).append(e)
                    if who == "c" and r == A.reps - 1:
                        save(outs, kdir, c["name"], "timed")   # output of the last timed repetition
            with open(timing_path, "a") as f:
                f.write(json.dumps({"kernel": kid, "case": c["name"], "cand_wall_ms": cw, "base_wall_ms": bw,
                                    "cand_event_ms": ce, "base_event_ms": be}) + "\n")
        print(f"[child {A.lang}] {kid}: checks {t_check:.1f} s, total {time.perf_counter() - t0:.1f} s", flush=True)
        progress("done", kid)
    except Exception:
        msg = traceback.format_exc()[-1500:].replace("\n", " | ").replace("\t", " ")
        print(f"[child {A.lang}] {kid}: ERROR {msg}", flush=True)
        progress("error", kid, msg)
        progress("done", kid)
        if not context_alive():
            print(f"[child {A.lang}] CUDA context unusable after {kid}; exiting for a restart", flush=True)
            sys.exit(3)
print(f"[child {A.lang}] all kernels done", flush=True)
