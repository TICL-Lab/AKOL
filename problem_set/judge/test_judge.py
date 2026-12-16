#!/usr/bin/env python3
"""Checks that need no GPU: argument passing for all nine kernels, the judge's own source rules, and the front end.

It builds tiny C libraries and uses host arrays in place of GPU arrays, with a stand-in for the judge."""

import ast
import ctypes
import http.server
import json
import pathlib
import subprocess
import sys
import tempfile
import threading
import types
import urllib.error
import urllib.request

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parent.parent / "third_party/HPCAgent-Bench/hpcagent_bench"
import front
import wrap


class Arr(np.ndarray):
    """A host array with CuPy's `.data.ptr`."""

    @property
    def data(self):
        return types.SimpleNamespace(ptr=self.ctypes.data)


def arr(shape, t):
    return (
        np.arange(int(np.prod(shape)), dtype={"f64": "f8", "i64": "i8", "i32": "i4"}[t])
        .reshape(shape)
        .view(Arr)
    )


S = dict(
    NI=3,
    NJ=4,
    NK=5,
    N=6,
    M=7,
    K=8,
    H=9,
    W=10,
    TSTEPS=2,
    npt=11,
    nnz_A=12,
    nnz_B=13,
    nnz_C_cap=14,
    alpha=1.5,
    beta=2.5,
    complement_sum=3,
    pair_bonus=1,
)
SHAPE = {
    "A": {"gemm": "NI,NK", "jacobi_2d": "N,N", "gemver": "N,N", "gramschmidt": "M,N"},
    "B": {"gemm": "NK,NJ", "jacobi_2d": "N,N"},
    "C": {"gemm": "NI,NJ"},
    "Q": {"gramschmidt": "M,N"},
    "R": {"gramschmidt": "N,N"},
    "L": {"trisolv": "N,N"},
    "table": {"nussinov": "N,N"},
    "imgIn": {"deriche": "W,H"},
    "imgOut": {"deriche": "W,H"},
}


def judge_rules():
    """The copied judge's own checks on Python submissions, loaded without its heavy dependencies."""
    tree = ast.parse((REPO / "harness/timer_audit.py").read_text())
    tree.body = [
        n
        for n in tree.body
        if not (isinstance(n, ast.ImportFrom) and n.module.startswith("elftools"))
    ]
    audit = types.ModuleType("timer_audit")
    sys.modules["timer_audit"] = audit
    audit.ELFFile = audit.SymbolTableSection = object
    exec(compile(tree, "timer_audit", "exec"), audit.__dict__)
    tree = ast.parse((REPO / "languages_offload.py").read_text())
    keep = [
        n
        for n in tree.body
        if getattr(n, "name", "") == "python_device_refusal"
        or (
            isinstance(n, (ast.AnnAssign, ast.Assign))
            and "PYTHON_" in ast.unparse(getattr(n, "target", None) or n.targets[0])
            and "ENV" not in ast.unparse(n)
        )
    ]
    import re
    from collections.abc import Sequence

    ns = dict(re=re, Sequence=Sequence)
    exec(compile(ast.Module([n for n in keep], []), "offload", "exec"), ns)
    return audit.python_refusal, ns["python_device_refusal"]


def check_arguments(tmp):
    timer, device = judge_rules()
    n = 0
    for kernel in front.KERNELS:
        k = wrap.abi(kernel)
        a = k["args"]
        lens = wrap.cubecl_len(k)
        names = [x for x, _, p in a if p]
        data = {
            x: arr(
                eval(SHAPE.get(x, {}).get(kernel, lens[x]) + ",", {}, S)
                if "," in SHAPE.get(x, {}).get(kernel, "")
                else (eval(lens[x], {}, S),),
                t,
            )
            for x, t, p in a
            if p
        }
        for x in names:
            assert data[x].size == eval(lens[x], {}, S), (kernel, x)
        # The C stub writes every value it received, and the address and last element of every array.
        body = "".join(
            f"g_o[{i}]=(double){x};" if not p else f"g_o[{i}]={x}[({lens[x]})-1]; g_q[{i}]={x};"
            for i, (x, t, p) in enumerate(a)
        )
        c = tmp / f"{kernel}.c"
        c.write_text(
            f"#include <stdint.h>\ndouble g_o[32]; const void *g_q[32]; const void *g_work=(void*)1; int64_t g_size=1;\nvoid {k['symbol']}({wrap.prompt_args(k['head'])['ARGS_C']}) {{ {body} g_work=workspace; g_size=workspace_size; }}\n"
        )
        lib = tmp / f"{kernel}.so"
        subprocess.run(["cc", "-shared", "-fPIC", "-o", lib, c], check=True)
        src = wrap.wrap_library(k, lib, wrap.hashlib.sha256(lib.read_bytes()).hexdigest())
        m = {}
        exec(src, m)
        assert (
            m[k["pyname"]](*[data[x] if x in data else S[x] for x in k["pyargs"].split()]) is None
        )
        L = ctypes.CDLL(str(lib))
        o = (ctypes.c_double * 32).in_dll(L, "g_o")
        q = (ctypes.c_void_p * 32).in_dll(L, "g_q")
        for i, (x, t, p) in enumerate(a):
            assert o[i] == (data[x].ravel()[-1] if p else S[x]), (kernel, x, o[i])
            if p:
                assert q[i] == data[x].ctypes.data, (kernel, x)
        assert (
            not ctypes.c_void_p.in_dll(L, "g_work").value
            and ctypes.c_int64.in_dll(L, "g_size").value == 0
        )
        for s in (src, wrap.wrap_julia(k, f"using CUDA\n{k['symbol']}!(x...) = nothing\n")):
            ast.parse(s)
            assert not timer(s) and not device([s], names), (kernel, timer(s), device([s], names))
        assert wrap.cubecl_glue(k).count("adopt(") == len(names)
        n += 1
        # The wrapper's argument order is the copied reference's own.
        ref = ast.parse(
            next(
                REPO.glob(f"benchmarks/scientific_computing/*/{kernel}/{kernel}_numpy.py")
            ).read_text()
        )
        f = next(x for x in ref.body if isinstance(x, ast.FunctionDef) and x.name == k["pyname"])
        assert [x.arg for x in f.args.args] == k["pyargs"].split(), kernel
    print(f"arguments: {n} kernels ok")


def use_judge_reader():
    """Put the copied sandbox's own path functions where front.py imports them from."""
    import os
    import stat

    tree = ast.parse((REPO / "harness/sandbox.py").read_text())
    tree.body = [
        n for n in tree.body if getattr(n, "name", "") in ("resolve_shared", "read_resolved")
    ]
    assert len(tree.body) == 2
    m = types.ModuleType("hpcagent_bench.harness.sandbox")
    m.__dict__.update(os=os, stat=stat, pathlib=pathlib, shared_dir=lambda: "/nowhere")
    exec(compile(tree, "sandbox", "exec"), m.__dict__)
    for n in ("hpcagent_bench", "hpcagent_bench.harness"):
        sys.modules[n] = types.ModuleType(n)
    sys.modules["hpcagent_bench.harness.sandbox"] = m


def check_front(tmp):
    use_judge_reader()
    seen = []

    class Judge(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            seen.append(
                (
                    self.path,
                    json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
                    dict(self.headers),
                )
            )
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"correct": true}')

    up = http.server.HTTPServer(("127.0.0.1", 0), Judge)
    threading.Thread(target=up.serve_forever, daemon=True).start()

    def session(track, good, bad):
        agent = tmp / track
        agent.mkdir()
        (agent / "good").write_text(good)
        (agent / "bad").write_text(bad)
        (tmp / "secret").write_text(good)
        s = front.make(track, agent, f"http://127.0.0.1:{up.server_port}", tmp / f"log-{track}", 0)
        threading.Thread(target=s.serve_forever, daemon=True).start()

        def post(route="/score", **b):
            b = {
                "kernel": "gemm",
                "language": track,
                "rank": 0,
                "episode_id": "e",
                "source_file": str(agent / "good"),
                **b,
            }
            try:
                return urllib.request.urlopen(
                    urllib.request.Request(
                        f"http://127.0.0.1:{s.server_port}{route}",
                        json.dumps(b).encode(),
                        {"Content-Type": "application/json", "X-HPCAgent-Bench-Defer": "1"},
                    )
                ).status
            except urllib.error.HTTPError as e:
                return e.code

        assert (
            post() == 200
            and post("/submit", library="/x.so", build=["-lfoo"], workspace_bytes="99") == 200
        )
        assert (
            set(seen[-1][1]) == {"kernel", "language", "rank", "episode_id", "build", "source"}
            and seen[-1][1]["build"] == []
            and seen[-1][0] == "/submit"
        )
        assert not any(h.lower().startswith("x-") for h in seen[-1][2])
        (agent / "link").symlink_to(tmp / "secret")
        n = len(seen)
        assert (
            post(source_file=str(agent / "bad"))
            == post(language="cuda" if track != "cpp_cuda" else "python")
            == post(source_file=str(tmp / "secret"))
            == post(source_file=str(agent / "../secret"))
            == post(source_file=str(agent / "link"))
            == post(kernel="nope")
            == 400
        )
        assert post("/profile") == 404 and len(seen) == n
        assert len((tmp / f"log-{track}" / "requests.jsonl").read_text().splitlines()) == 8
        return seen[-1][1]

    G = HERE.parent / "gemm"
    for track, f in (
        ("cpp_cuda", "candidate.cu"),
        ("python_triton", "candidate.py"),
        ("python_warp", "candidate.py"),
        ("julia_cuda", "candidate.jl"),
        ("julia_ka", "candidate.jl"),
    ):
        src = (G / track / f).read_text()
        sent = session(
            track,
            src,
            src
            + (
                '\nasm("nop");'
                if f.endswith("cu")
                else "\nRawKernel"
                if f.endswith("py")
                else "\nllvmcall"
            ),
        )
        assert sent["language"] == wrap.TRACKS[track][0] and (
            sent["source"] == src or repr(src) in sent["source"]
        )
    print("front end: 5 tracks ok")


with tempfile.TemporaryDirectory() as d:
    check_arguments(pathlib.Path(d))
    check_front(pathlib.Path(d))
