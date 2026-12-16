"""Turn a solution in any track into something HPCAgent-Bench's copied judge already grades.

The judge passes GPU arrays to a Python function and times the call with GPU events (its `python` delivery with
HPCAGENT_BENCH_PYTHON_DEVICE=1, the route it uses for Triton). For Julia, Rust and Kokkos we generate that function: it
passes the same device pointers on and copies nothing. Inputs, hidden cases, checks, timing and scoring stay the judge's."""

import hashlib
import os
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from render_prompts import args as prompt_args
from render_prompts import load

HOME = pathlib.Path(
    os.environ.get("AKOL_HOME", "/opt/akol")
)  # under /opt, which the judge treats as toolchain
WORK = pathlib.Path(
    os.environ.get("AKOL_WORK", "/var/akol")
)  # build folders; not under /opt, which sealed builds cannot write
# track: (language sent to the judge, how the solution is delivered)
TRACKS = {
    "cpp_cuda": ("cuda", "native"),
    "python_triton": ("triton-device", "native"),
    "python_warp": ("python", "native"),
    "julia_cuda": ("python", "julia"),
    "julia_ka": ("python", "julia"),
    "cpp_kokkos": ("python", "library"),
    "rust_cuda": ("python", "library"),
    "rust_cubecl": ("python", "library"),
}
CT = {"f64": "c_double", "i64": "c_int64", "i32": "c_int32"}
JL = {"f64": "Float64", "i64": "Int64", "i32": "Int32"}
SIZE = {"f64": 8, "i64": 8, "i32": 4}


def abi(kernel):
    """Arguments in HPCAgent-Bench's C order: pointers by name, then scalars by name (the workspace pair is always null)."""
    k, _ = load(HERE.parent / f"templates/kernels/{kernel}.md")
    a = [x.split(":") for x in k["args"].split(", ")]
    a = sorted(x for x in a if x[1][-1] == "*") + sorted(x for x in a if x[1][-1] != "*")
    return dict(
        k,
        kernel=kernel,
        args=[(n, t.rstrip("*"), t[-1] == "*") for n, t in a],
        derive=dict(x.split("=", 1) for x in k.get("derive", "").split()),
        head=k,
    )


def module(k, setup, call):
    derived = "".join(f"    {n} = {e}\n" for n, e in k["derive"].items())
    return f"{setup}\n\ndef {k['pyname']}({', '.join(k['pyargs'].split())}):\n{derived}    {call}\n"


def wrap_library(k, lib, sha):
    """Call a C function in a built library. The workspace pair is null in every track."""
    types = [("ctypes.c_void_p" if p else "ctypes." + CT[t]) for _, t, p in k["args"]] + [
        "ctypes.c_void_p",
        "ctypes.c_int64",
    ]
    setup = (
        f"import ctypes, hashlib, pathlib\n_path = {str(lib)!r}\nif hashlib.sha256(pathlib.Path(_path).read_bytes()).hexdigest() != {sha!r}:\n"
        f"    raise RuntimeError('the built library changed after it was built')\n_lib = ctypes.CDLL(_path)\n"
        f"if hasattr(_lib, 'akol_init'):\n    _lib.akol_init()\n_f = _lib.{k['symbol']}\n_f.restype = None\n_f.argtypes = [{', '.join(types)}]"
    )
    return module(
        k,
        setup,
        f"_f({', '.join([n + '.data.ptr' if p else n for n, _, p in k['args']] + ['None', '0'])})",
    )


def wrap_julia(k, src):
    """Load the solution into a Julia session inside the judge's process; kernels compile during the warmup call."""
    a = k["args"]
    glue = (
        f"__akol_call({', '.join(f'{n}::Int64, len_{n}::Int64' if p else f'{n}::{JL[t]}' for n, t, p in a)}) = begin\n"
        f"    AkolCandidate.{k['symbol']}!({', '.join(f'unsafe_wrap(CuArray, CuPtr{{{JL[t]}}}({n}), len_{n})' if p else n for n, t, p in a)})\n    CUDA.synchronize()\n    nothing\nend"
    )
    env = {
        "PYTHON_JULIACALL_EXE": f"{HOME}/julia/bin/julia",
        "PYTHON_JULIACALL_PROJECT": f"{HOME}/julia-project",
        "PYTHON_JULIACALL_HANDLE_SIGNALS": "no",
        "PYTHON_JULIACALL_STARTUP_FILE": "no",
        "JULIA_PKG_OFFLINE": "true",
    }
    setup = (
        f"import os\nos.environ.update({env!r})\n_cache = os.environ.get('XDG_CACHE_HOME', '').strip() or os.path.expanduser('~/.cache')\n"
        f"os.environ['JULIA_DEPOT_PATH'] = _cache + '/akol-julia:{HOME}/julia-depot'\nfrom juliacall import Main as _jl\n_jl.seval('using CUDA, KernelAbstractions')\n_jl.seval('module AkolCandidate end')\n"
        f"_jl.seval('(s) -> Base.include_string(AkolCandidate, s, \"candidate.jl\")')({src!r})\n_call = _jl.seval({glue!r})"
    )
    return module(
        k, setup, f"_call({', '.join(f'{n}.data.ptr, {n}.size' if p else n for n, _, p in a)})"
    )


def cubecl_glue(k):
    """C entry for CubeCL: give each judge array to CubeCL as a buffer handle, without copying (see adopt in lib.rs)."""
    a = k["args"]
    return (
        f'#[no_mangle] pub unsafe extern "C" fn {k["symbol"]}({prompt_args(k["head"])["ARGS_RS"]}) {{\n    let _ = (workspace, workspace_size);\n    let client = client();\n'
        + "".join(
            f"    let h_{n} = adopt(client, {n} as u64, LEN_{n});\n".replace(
                f"LEN_{n}", f"({cubecl_len(k)[n]}) as usize * {SIZE[t]}"
            )
            for n, t, p in a
            if p
        )
        + f"    candidate::{k['symbol']}(client, {', '.join('&h_' + n if p else n for n, _, p in a)});\n    release(client);\n}}\n"
    )


LENGTHS = {
    "gemm": "A=NI*NK B=NK*NJ C=NI*NJ",
    "jacobi_2d": "A=N*N B=N*N",
    "azimint_hist": "data=N radius=N out=npt",
    "gemver": "A=N*N u1=N u2=N v1=N v2=N w=N x=N y=N z=N",
    "gramschmidt": "A=M*N Q=M*N R=N*N",
    "deriche": "imgIn=W*H imgOut=W*H",
    "nussinov": "seq=N table=N*N",
    "trisolv": "L=N*N b=N x=N",
    "spgemm_hash": "A_indices=nnz_A A_indptr=M+1 B_indices=nnz_B B_indptr=K+1 C_indices=nnz_C_cap C_indptr=M+1",
}
cubecl_len = lambda k: dict(x.split("=") for x in LENGTHS[k["kernel"]].split())


def plan(track, kernel, src, work):
    """Files to write into the track's build folder, the build command, and the library it makes."""
    k = abi(kernel)
    if track == "cpp_kokkos":
        K = HOME / "kokkos"
        return (
            {"candidate.cpp": src},
            [
                f"{K}/bin/nvcc_wrapper",
                "-std=c++20",
                "-O3",
                "-extended-lambda",
                "-arch=sm_90",
                "-fPIC",
                "-shared",
                f"-I{K}/include",
                "candidate.cpp",
                "init.cpp",
                "-o",
                "lib.so",
                f"-L{K}/lib",
                f"-L{K}/lib64",
                "-lkokkoscontainers",
                "-lkokkoscore",
                f"-Wl,-rpath,{K}/lib:{K}/lib64",
            ],
            work / "lib.so",
        )
    cargo = [f"{HOME}/cargo/bin/cargo", "build", "--release", "--offline", "--locked"]
    files = (
        {"kernels/src/lib.rs": src}
        if track == "rust_cuda"
        else {"src/candidate.rs": src, "src/entry.rs": cubecl_glue(k)}
    )
    return files, cargo, work / "target" / "release" / "libakol_candidate.so"


def build(track, kernel, src):
    """Build with the judge's own sealed build (sandbox.finalize_build), so a compiler cannot read hidden inputs.
    Its check for clocks and sleeps runs on Kokkos libraries; Rust's standard library always imports some, so Rust
    is checked in the source only. Returns (library, sha256, log)."""
    from hpcagent_bench.harness import sandbox

    work, target = WORK / track, WORK / track / "target"
    files, cmd, out = plan(track, kernel, src, work)
    stage(track, files, work)
    out.unlink(missing_ok=True)
    env = {
        "HOME": str(work),
        "PATH": f"{HOME}/cargo/bin:{os.environ.get('PATH', '')}",
        "CARGO_HOME": f"{HOME}/cargo",
        "RUSTUP_HOME": f"{HOME}/rustup",
        "CARGO_TARGET_DIR": str(target),
        "CARGO_NET_OFFLINE": "true",
    }
    r = sandbox.finalize_build(
        [["env", *(f"{n}={v}" for n, v in env.items()), *cmd]],
        work,
        out,
        as_exe=False,
        audit=track == "cpp_kokkos",
    )
    if not r.ok:
        return None, "", r.log[-8000:]
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    lib = HOME / "builds" / f"{sha}.so"
    lib.parent.mkdir(parents=True, exist_ok=True)
    if not lib.exists():
        shutil.copy2(out, lib)
    return lib, sha, r.log[-8000:]


def stage(track, files, work):
    """The track's template with the solution in place."""
    shutil.copytree(
        HERE / "templates" / ("kokkos" if track == "cpp_kokkos" else track),
        work,
        dirs_exist_ok=True,
    )
    for name, text in files.items():
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        (work / name).write_text(text)


def deliver(track, kernel, src):
    """(language, source for the judge, build log); source is None when the build failed."""
    language, how = TRACKS[track]
    if how == "native":
        return language, src, ""
    if how == "julia":
        return language, wrap_julia(abi(kernel), src), ""
    lib, sha, log = build(track, kernel, src)
    return language, lib and wrap_library(abi(kernel), lib, sha), log
