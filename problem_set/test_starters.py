#!/usr/bin/env python3
"""Run every starting version on the CPU and compare it with the kernel's formula. No GPU needed.

  test_starters.py [--tracks cpp_cuda,...] [--julia <julia>] [--rustc <rustc>] [--cubecl]

Small stand-ins replace each framework: they run the launches in order, once with threads counting up and once counting
down, so a kernel whose threads depend on each other gives different answers. Warp is the real package, on its CPU device.
This checks the algorithms, the argument order, the array sizes and the host and kernel syntax of C++, Julia, Rust and
Python. It does not check that the real GPU compilers accept the files. `--cubecl` also type-checks the
CubeCL files against the real CubeCL crate (needs cargo and the network on first use). A track whose tool is missing is reported as SKIPPED."""

import argparse
import ctypes
import importlib.util
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import types

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "judge")]
import wrap

import check_prompts as CP
import check_source

DT = {"f64": np.float64, "i64": np.int64, "i32": np.int32}
CT = {"f64": ctypes.c_double, "i64": ctypes.c_int64}
EXT = {
    "cpp_cuda": "cu",
    "cpp_kokkos": "cpp",
    "julia_cuda": "jl",
    "julia_ka": "jl",
    "python_triton": "py",
    "python_warp": "py",
    "rust_cuda": "rs",
    "rust_cubecl": "rs",
}
KERNELS = sorted(wrap.LENGTHS)


class Arr(np.ndarray):
    """A host array with CuPy's `.data.ptr`."""

    @property
    def data(self):
        return types.SimpleNamespace(ptr=self.ctypes.data)


def case(k, seed):
    """Arguments by name, and the expected arrays."""
    a = wrap.abi(k)
    rng = np.random.default_rng(seed)
    names = a["pyargs"].split()
    vals = list(CP.inputs(rng)[k])
    if k == "azimint_hist" and seed:  # points exactly on the bin edges and just below them
        e = 0.1 + np.arange(97) * ((0.9 - 0.1) / 97)
        r = np.concatenate([[0.1, 0.9], e, np.nextafter(e[1:], 0), 0.1 + 0.8 * rng.random(3000)])
        vals = [rng.random(r.size), r, 97, np.zeros(97)]
    t = {n: ty for n, ty, p in a["args"] if p}
    x = {n: np.array(v, DT[t[n]], order="C") if n in t else v for n, v in zip(names, vals)}
    if k == "spgemm_hash":
        x["C_indices"][:] = -1
    want = {n: v.copy() if n in t else v for n, v in x.items()}
    getattr(CP, k)(*[want[n] for n in names])
    full = dict(x)
    env = {n: v for n, v in x.items()}
    for n, e in a["derive"].items():
        full[n] = int(eval(e, {}, env))
    return a, x, full, want


def compare(a, got, want):
    return [
        n
        for n, t, p in a["args"]
        if p
        and not (
            np.array_equal(got[n], want[n])
            if t != "f64"
            else np.allclose(got[n], want[n], rtol=1e-10, atol=1e-12)
        )
    ]


# ---------------------------------------------------------------- C++: a header in place of CUDA or Kokkos
CUDA_H = """#pragma once
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <algorithm>
using std::max; using std::min; using std::sqrt; using std::exp; using std::pow;
struct dim3 { unsigned x, y, z; dim3(long a = 1, long b = 1, long c = 1) : x(a), y(b), z(c) {} };
static dim3 blockIdx, threadIdx, blockDim, gridDim;
#define __global__ static
#define __restrict__ __restrict
extern "C" int g_down;
template <class T> void cudaMalloc(T **p, size_t n) { *p = (T *)malloc(n); memset((void *)*p, 0xA5, n); }
static void cudaFree(void *p) { free(p); }
template <class F> void run(dim3 g, dim3 b, F f) {
    gridDim = g; blockDim = b; long n = (long)g.x * g.y * g.z * b.x * b.y * b.z;
    for (long q = 0; q < n; q++) { long t = g_down ? n - 1 - q : q;
        threadIdx = dim3(t % b.x, t / b.x % b.y, t / b.x / b.y % b.z); t /= (long)b.x * b.y * b.z; blockIdx = dim3(t % g.x, t / g.x % g.y, t / g.x / g.y); f(); } }
"""
KOKKOS_H = """#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
extern "C" int g_down;
#define KOKKOS_LAMBDA [=]
#define __restrict__ __restrict
namespace Kokkos {
struct Cuda {}; struct CudaSpace {}; struct LayoutRight {}; struct MemoryUnmanaged {}; template <int> struct Rank {};
using std::max; using std::min; using std::sqrt; using std::exp; using std::pow;
template <class> struct RangePolicy { int64_t a, b; RangePolicy(int64_t x, int64_t y) : a(x), b(y) {} };
template <class, class> struct MDRangePolicy { int64_t a[2], b[2]; MDRangePolicy(const int64_t (&x)[2], const int64_t (&y)[2]) { for (int i = 0; i < 2; i++) a[i] = x[i], b[i] = y[i]; } };
template <class S, class F> void parallel_for(const char *, RangePolicy<S> p, F f) { for (int64_t q = 0; q < p.b - p.a; q++) f(g_down ? p.b - 1 - q : p.a + q); }
template <class S, class R, class F> void parallel_for(const char *, MDRangePolicy<S, R> p, F f) {
    int64_t n = p.b[0] - p.a[0], m = p.b[1] - p.a[1]; for (int64_t q = 0; q < n * m; q++) { int64_t t = g_down ? n * m - 1 - q : q; f(p.a[0] + t / m, p.a[1] + t % m); } }
template <class S> void *kokkos_malloc(size_t n) { void *p = malloc(n); memset(p, 0xA5, n); return p; }
template <class S> void kokkos_free(void *p) { free(p); }
inline void fence() {}
template <class T, class, class, class> struct View; template <class T, class L, class S, class M> struct View<T **, L, S, M> { T *p; int64_t n, m; View(T *q, int64_t a, int64_t b) : p(q), n(a), m(b) {} T &operator()(int64_t i, int64_t j) const { return p[i * m + j]; } };
}
"""


def call_c(lib, a, full, down):
    L = ctypes.CDLL(str(lib))
    ctypes.c_int.in_dll(L, "g_down").value = down
    f = getattr(L, a["symbol"])
    f.restype = None
    f(
        *[ctypes.c_void_p(full[n].ctypes.data) if p else CT[t](full[n]) for n, t, p in a["args"]],
        ctypes.c_void_p(),
        ctypes.c_int64(0),
    )


def cpp(track, k, tmp, opt):
    src = (HERE / k / track / f"candidate.{EXT[track]}").read_text()
    if track == "cpp_cuda":
        src = '#include <cstring>\n#include "cuda_stub.h"\n' + re.sub(
            r"(\w+)<<<(.+)>>>\((.*)\);",
            lambda m: (
                f"{{ auto go_ = [&](dim3 g_, dim3 b_) {{ run(g_, b_, [&] {{ {m[1]}({m[3]}); }}); }}; go_({m[2]}); }}"
            ),
            src,
        )
    (tmp / "cuda_stub.h").write_text(CUDA_H)
    (tmp / "Kokkos_Core.hpp").write_text(KOKKOS_H)
    c = tmp / f"{track}_{k}.cpp"
    c.write_text(src + '\nextern "C" { int g_down = 0; }\n')
    lib = c.with_suffix(".so")
    subprocess.run(
        [
            opt.cxx,
            "-std=c++20",
            "-O1",
            "-ffp-contract=off",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            "-Wall",
            "-Werror",
            "-Wno-unused-variable",
            "-Wno-unused-function",
            "-Wno-unused-but-set-variable",
            "-shared",
            "-fPIC",
            f"-I{tmp}",
            c,
            "-o",
            lib,
        ],
        check=True,
    )
    return lambda a, x, full, down: call_c(lib, a, full, down)


# ---------------------------------------------------------------- Python
class Tn(np.ndarray):
    """A Triton value: a NumPy array that keeps its type for single values too."""

    def __array_wrap__(s, o, context=None, return_scalar=False):
        return np.asarray(o).view(Tn)

    def to(s, t):
        return np.asarray(s).astype(t).view(Tn)


def tn(v, t=None):
    return np.array(v, t).view(Tn)


class Ptr:
    def __init__(s, a, o=0):
        s.a, s.o = a, o

    def __add__(s, o):
        return Ptr(s.a, s.o + np.asarray(o))

    def __sub__(s, o):
        return Ptr(s.a, s.o - np.asarray(o))


def triton_modules(state):
    tl = types.ModuleType("triton.language")
    tl.float64, tl.int64, tl.int32, tl.constexpr = np.float64, np.int64, np.int32, "constexpr"

    def at(p, mask):
        o = np.atleast_1d(np.asarray(p.o))
        m = np.ones(o.shape, bool) if mask is None else np.broadcast_to(np.asarray(mask), o.shape)
        assert ((o[m] >= 0) & (o[m] < p.a.size)).all(), "access outside the array"
        return o, m

    def load(p, mask=None, other=None):
        o, m = at(p, mask)
        r = np.full(o.shape, 0 if other is None else other, p.a.dtype)
        r[m] = p.a[o[m]]
        return r.reshape(np.shape(p.o)).view(Tn)

    def store(p, v, mask=None):
        o, m = at(p, mask)
        assert len(set(o[m])) == m.sum()
        p.a[o[m]] = np.broadcast_to(np.asarray(v), o.shape)[m]

    tl.load, tl.store = load, store
    tl.program_id = lambda i: tn(state["id"][i], np.int32)
    tl.arange = lambda a, b: tn(np.arange(a, b), np.int32)
    tl.zeros = lambda s, dtype: tn(np.zeros(s, dtype))
    tl.full = lambda s, v, t: tn(np.full(s, v, t))
    tl.where = lambda c, a, b: tn(np.where(c, a, b))
    tl.maximum = lambda a, b: tn(np.maximum(a, b))
    tl.sqrt = lambda v: tn(np.sqrt(v))
    tl.sum = lambda v, axis: tn(np.sum(v, axis=axis))

    class jit:
        def __init__(s, f):
            s.f = f

        def __getitem__(s, grid):
            def go(*args, **kw):
                assert kw.pop("num_warps", 1) and kw.pop("num_stages", 1)
                names = s.f.__code__.co_varnames
                ann = s.f.__annotations__
                v = {**dict(zip(names, args)), **kw}
                v = {
                    n: Ptr(x.reshape(-1))
                    if isinstance(x, np.ndarray)
                    else x
                    if ann.get(n) == "constexpr"
                    else tn(x, ann.get(n, np.int64))
                    for n, x in v.items()
                }
                g = (*grid, 1, 1)[:3]
                ids = [(x, y, z) for z in range(g[2]) for y in range(g[1]) for x in range(g[0])]
                for i in ids[::-1] if state["down"] else ids:
                    state["id"] = i
                    s.f(**v)

            return go

    tr = types.ModuleType("triton")
    tr.jit = jit
    tr.cdiv = lambda a, b: -(-a // b)
    tr.language = tl
    to = types.ModuleType("torch")
    to.float64, to.int64, to.int32 = np.float64, np.int64, np.int32
    to.as_tensor = lambda x: np.asarray(x)

    def empty(*s, dtype, device):
        a = np.empty(s, dtype)
        a.view(np.uint8)[:] = 0xA5
        return a

    to.empty = empty
    return {"triton": tr, "triton.language": tl, "torch": to}


def python(track, k, tmp, opt):
    src = (HERE / k / track / "candidate.py").read_text()
    state = {"down": 0}
    if track == "python_triton":
        sys.modules.update(triton_modules(state))
    f = tmp / f"{track}_{k}.py"
    f.write_text(src.replace("cuda:0", "cpu"))
    sp = importlib.util.spec_from_file_location(f.stem, f)
    m = importlib.util.module_from_spec(sp)
    sys.modules[f.stem] = m
    sp.loader.exec_module(m)

    def go(a, x, full, down):
        state["down"] = down
        r = getattr(m, a["pyname"])(
            *[x[n].view(Arr) if isinstance(x[n], np.ndarray) else x[n] for n in a["pyargs"].split()]
        )
        assert r is None

    return go


# ---------------------------------------------------------------- Rust: stand-in crates as modules in one file
RUST = """#![allow(warnings)]
#[no_mangle] pub static mut g_down: i32 = 0;
static mut POS: [[u32; 3]; 3] = [[0; 3]; 3];
pub trait Dim { fn d(self) -> [u32; 3]; }
impl Dim for u32 { fn d(self) -> [u32; 3] { [self, 1, 1] } }
impl Dim for (u32, u32, u32) { fn d(self) -> [u32; 3] { [self.0, self.1, self.2] } }
pub unsafe fn each(g: [u32; 3], b: [u32; 3], mut f: impl FnMut()) {
    let t: u64 = b.iter().map(|x| *x as u64).product(); let n = t * g.iter().map(|x| *x as u64).product::<u64>(); let s = |q: u64, e: [u32; 3]| [(q % e[0] as u64) as u32, (q / e[0] as u64 % e[1] as u64) as u32, (q / e[0] as u64 / e[1] as u64) as u32];
    for q in 0..n { let q = if g_down != 0 { n - 1 - q } else { q }; POS = [s(q / t, g), s(q % t, b), b]; f(); }
}
"""
RUST_CUDA = (
    RUST
    + """
pub mod cuda_std { pub mod prelude { pub use super::thread; } pub mod thread { use crate::POS;
    pub fn block_idx_x() -> u32 { unsafe { POS[0][0] } } pub fn block_idx_y() -> u32 { unsafe { POS[0][1] } } pub fn thread_idx_x() -> u32 { unsafe { POS[1][0] } } pub fn thread_idx_y() -> u32 { unsafe { POS[1][1] } }
    pub fn block_dim_x() -> u32 { unsafe { POS[2][0] } } pub fn block_dim_y() -> u32 { unsafe { POS[2][1] } } } }
pub struct Module; impl Module { pub fn get_function(&self, _: &str) -> Result<(), ()> { Ok(()) } } pub fn module() -> Module { Module }
pub mod cust { pub mod prelude {
    pub struct StreamFlags; impl StreamFlags { pub const DEFAULT: Self = Self; }
    pub struct Stream; impl Stream { pub fn new(_: StreamFlags, _: Option<()>) -> Result<Self, ()> { Ok(Self) } pub fn synchronize(&self) -> Result<(), ()> { Ok(()) } }
    pub struct DeviceBuffer<T>(Vec<T>); impl<T: Copy> DeviceBuffer<T> { pub unsafe fn uninitialized(n: usize) -> Result<Self, ()> { let mut v = Vec::<T>::with_capacity(n); std::ptr::write_bytes(v.as_mut_ptr(), 0xA5, n); v.set_len(n); Ok(Self(v)) } pub fn as_device_ptr(&self) -> *mut T { self.0.as_ptr() as *mut T } }
} }
macro_rules! launch { ($f:ident<<<$g:expr, $b:expr, $s:expr, $q:ident>>>($($a:expr),* $(,)?)) => {{ let _ = &$q; let (g, b) = (crate::Dim::d($g), crate::Dim::d($b)); crate::each(g, b, || crate::$f($($a),*)); Ok::<(), ()>(()) }} }
"""
)
RUST_CUBE = (
    RUST
    + """
pub mod cubecl {
    pub mod client { pub struct Client; impl Client { pub fn empty(&self, n: usize) -> crate::cubecl::server::Handle { let v = vec![0xA5A5A5A5A5A5A5A5u64; n / 8 + 1]; crate::cubecl::server::Handle(Box::leak(v.into_boxed_slice()).as_mut_ptr() as *mut u8, n) } } }
    pub mod server { #[derive(Clone)] pub struct Handle(pub *mut u8, pub usize); }
    pub mod prelude {
        pub fn select<T>(c: bool, a: T, b: T) -> T { if c { a } else { b } }
        pub enum CubeCount { Static(u32, u32, u32) } pub struct CubeDim(pub [u32; 3]); impl CubeDim { pub fn new_3d(x: u32, y: u32, z: u32) -> Self { Self([x, y, z]) } }
        pub struct BufferArg(pub *mut u8, pub usize, pub usize); impl BufferArg { pub unsafe fn from_raw_parts(h: crate::cubecl::server::Handle, n: usize) -> Self { Self(h.0, h.1, n) }
            pub unsafe fn get<'a, T>(&self) -> &'a [T] { assert!(self.2 * std::mem::size_of::<T>() <= self.1); std::slice::from_raw_parts(self.0 as *const T, self.2) } pub unsafe fn get_mut<'a, T>(&self) -> &'a mut [T] { assert!(self.2 * std::mem::size_of::<T>() <= self.1); std::slice::from_raw_parts_mut(self.0 as *mut T, self.2) } }
    }
}
"""
)


def rust(track, k, tmp, opt):
    src = (HERE / k / track / "candidate.rs").read_text()
    a = wrap.abi(k)
    src = re.sub(r"#!\[allow\(.*\)\]\n", "", src)
    if track == "rust_cuda":
        fn = dict(re.findall(r'let (\w+) = crate::module\(\)\.get_function\("(\w+)"\)', src))
        head = RUST_CUDA
        src = (
            src.replace("use cuda_std::", "use crate::cuda_std::")
            .replace("use cust::", "use crate::cust::")
            .replace("#[kernel]\n", "")
        )
        src = re.sub(r"launch!\((\w+)<<<", lambda m: f"launch!({fn[m[1]]}<<<", src)
    else:
        head = RUST_CUBE
        src = src.replace("use cubecl::", "use crate::cubecl::")
        for f, ps in re.findall(r"#\[cube\(launch_unchecked\)\]\nfn (\w+)\((.*)\)", src):
            ps = [p.split(": ", 1) for p in ps.split(", ")]
            ar = [
                (n, "mut " in t, t.split("[")[1][:-1]) if "[" in t else (n, None, t) for n, t in ps
            ]
            src += (
                f"\npub mod {f} {{ use crate::cubecl::{{client::Client, prelude::*}}; pub unsafe fn launch_unchecked(_: &Client, count_: CubeCount, dim_: CubeDim, "
                + ", ".join(f"{n}: {t if w is None else 'BufferArg'}" for n, w, t in ar)
                + f") {{ let CubeCount::Static(x_, y_, z_) = count_; crate::each([x_, y_, z_], dim_.0, || super::{f}("
                + ", ".join(
                    n if w is None else f"{n}.get{'_mut' if w else ''}::<{t}>()" for n, w, t in ar
                )
                + ")); } }"
            )
        src = src.replace("#[cube(launch_unchecked)]\n", "")
        src = re.sub(
            r"\b(CUBE_POS|UNIT_POS|CUBE_DIM)_([XY])\b",
            lambda m: (
                f"(unsafe {{ crate::POS[{['CUBE_POS', 'UNIT_POS', 'CUBE_DIM'].index(m[1])}][{'XY'.index(m[2])}] }})"
            ),
            src,
        )
        al = wrap.cubecl_len(a)
        R = {"f64": "f64", "i64": "i64", "i32": "i32"}
        src += (
            f'\n#[no_mangle] pub unsafe extern "C" fn {a["symbol"]}_c('
            + ", ".join(f"{n}: {'*mut ' if p else ''}{R[t]}" for n, t, p in a["args"])
            + f", _w: *mut u8, _s: i64) {{ use crate::cubecl::server::Handle; {a['symbol']}(&crate::cubecl::client::Client, "
            + ", ".join(
                f"&Handle({n} as *mut u8, (({al[n]}) as usize) * {wrap.SIZE[t]})" if p else n
                for n, t, p in a["args"]
            )
            + "); }"
        )
        a = {**a, "symbol": a["symbol"] + "_c"}
    c = tmp / f"{track}_{k}.rs"
    c.write_text(head + src)
    lib = c.with_suffix(".so")
    subprocess.run(
        [
            opt.rustc,
            "--edition",
            "2021",
            "--crate-type",
            "cdylib",
            "-C",
            "debug-assertions=on",
            "-C",
            "opt-level=1",
            "-o",
            lib,
            c,
        ],
        check=True,
    )
    return lambda _, x, full, down: call_c(lib, a, full, down)


# ---------------------------------------------------------------- Julia: stand-in modules, one process for all kernels
JULIA = """
module CUDA
export CuVector, CuArray, @cuda, blockIdx, threadIdx, blockDim, CUDABackend
const CuVector = Vector; const CuArray = Array; struct CUDABackend end
const pos = Ref(((1, 1), (1, 1), (1, 1))); const down = Ref(false); xy(t) = (x = t[1], y = t[2]); two(t::Tuple) = t; two(n) = (n, 1)
blockIdx() = xy(pos[][1]); threadIdx() = xy(pos[][2]); blockDim() = xy(pos[][3]); unsafe_free!(x) = nothing
function go(f, threads, blocks, args...)
    b, g = two(threads), two(blocks); ids = vec([((gx, gy), (x, y), b) for x in 1:b[1], y in 1:b[2], gx in 1:g[1], gy in 1:g[2]])
    for p in (down[] ? reverse(ids) : ids); pos[] = p; r = f(args...); r === nothing || error("a kernel must return nothing"); end
end
macro cuda(ex...)
    c = ex[end]; kw = Dict(e.args[1] => e.args[2] for e in ex[1:end-1]); esc(:($(go)($(c.args[1]), $(kw[:threads]), $(kw[:blocks]), $(c.args[2:end]...))))
end
end
module KernelAbstractions
export @kernel, @index, @Const
const idx = Ref((1, 1)); const size2 = Ref((1, 1)); using ..CUDA
allocate(_, T, n) = Vector{T}(undef, n); unsafe_free!(x) = nothing; synchronize(_) = nothing
macro index(a, b) b == :Linear ? :(idx[][1] + (idx[][2] - 1) * size2[][1]) : :(idx[]) end
two(t::Tuple) = t; two(n) = (n, 1)
function go(f, n, args...)
    size2[] = two(n); ids = vec([(x, y) for x in 1:size2[][1], y in 1:size2[][2]]); for p in (CUDA.down[] ? reverse(ids) : ids); idx[] = p; f(args...); end
end
macro kernel(f)
    h = f.args[1]; name = h.args[1]; body = Symbol(name, "_body"); ps = [p isa Expr && p.head == :macrocall ? p.args[end] : p for p in h.args[2:end]]
    esc(quote function $body($(ps...)); $(f.args[2]); nothing; end; $name(backend, group) = (args...; ndrange) -> $(go)($body, ndrange, args...); end)
end
end
"""


def julia(track, cases, tmp, opt):
    """Returns {(kernel, seed, down): arrays} after running everything in one Julia process."""
    s = JULIA
    T = {"f64": "Float64", "i64": "Int64", "i32": "Int32"}
    out = {}
    for k in KERNELS:
        s += (
            f"module M_{k}\n"
            + (HERE / k / track / "candidate.jl")
            .read_text()
            .replace("using CUDA, KernelAbstractions", "using ..CUDA, ..KernelAbstractions")
            .replace("using CUDA\n", "using ..CUDA\n")
            + "end\n"
        )
    for i, (k, seed, down, a, full) in enumerate(cases):
        for n, t, p in a["args"]:
            if p:
                full[n].tofile(tmp / f"{i}_{n}")
                s += f'v_{n} = Vector{{{T[t]}}}(undef, {full[n].size}); read!("{tmp}/{i}_{n}", v_{n})\n'
        s += (
            f"CUDA.down[] = {'true' if down else 'false'}; M_{k}.{a['symbol']}!("
            + ", ".join(f"v_{n}" if p else f"{T[t]}({full[n]!r})" for n, t, p in a["args"])
            + ")\n"
            + "".join(f'write("{tmp}/{i}_{n}", v_{n})\n' for n, t, p in a["args"] if p)
        )
    f = tmp / f"{track}.jl"
    f.write_text(s)
    subprocess.run([opt.julia, "--startup-file=no", "--check-bounds=yes", "-O1", f], check=True)
    for i, (k, seed, down, a, full) in enumerate(cases):
        out[k, seed, down] = {
            n: np.fromfile(tmp / f"{i}_{n}", DT[t]).reshape(full[n].shape)
            for n, t, p in a["args"]
            if p
        }
    return out


def cubecl_check(tmp, opt):
    d = tmp / "cubecl"
    (d / "src").mkdir(parents=True)
    (d / "Cargo.toml").write_text(
        '[package]\nname = "check"\nversion = "0.1.0"\nedition = "2021"\n[dependencies]\ncubecl = { version = "=0.11.4", default-features = false }\n'
    )
    for k in KERNELS:
        shutil.copy(HERE / k / "rust_cubecl/candidate.rs", d / "src" / f"{k}.rs")
    (d / "src/lib.rs").write_text("".join(f"pub mod {k};\n" for k in KERNELS))
    r = subprocess.run(
        [
            "cargo",
            "check",
            "-q",
            "-j",
            "3",
            "--target-dir",
            str(pathlib.Path(tempfile.gettempdir()) / "akol-cubecl-check"),
        ],
        cwd=d,
    ).returncode
    print(
        "rust_cubecl: "
        + ("REJECTED by the real CubeCL crate" if r else "accepted by the real CubeCL crate")
    )
    return bool(r)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tracks", default=",".join(EXT))
    p.add_argument("--cxx", default="clang++")
    p.add_argument("--rustc", default="rustc")
    p.add_argument("--julia", default="julia")
    p.add_argument("--cubecl", action="store_true")
    opt = p.parse_args()
    bad = 0
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="starters-"))
    np.seterr(invalid="ignore")  # lanes past the end compute 0 / 0 and are masked out
    for track in opt.tracks.split(","):
        rejected = [
            k
            for k in KERNELS
            if check_source.check(track, (HERE / k / track / f"candidate.{EXT[track]}").read_text())
        ]
        wrong = []
        missing = {"cpp": opt.cxx, "rus": opt.rustc, "jul": opt.julia}.get(track[:3])
        missing = missing and not shutil.which(missing)
        if track == "python_warp":
            try:
                import warp

                warp.config.quiet = True
            except ImportError:
                missing = True
        if missing:
            print(f"{track}: SKIPPED, tool not installed; source rules {rejected or 'ok'}")
            bad += bool(rejected)
            continue
        runs = [
            (k, seed, down, *case(k, seed))
            for k in KERNELS
            for seed in (0, 1)
            for down in ((0,) if track == "python_warp" else (0, 1))
        ]
        if track.startswith("julia"):
            res = julia(track, [(k, s, d, a, full) for k, s, d, a, x, full, w in runs], tmp, opt)
            wrong = [(k, n) for k, s, d, a, x, full, w in runs for n in compare(a, res[k, s, d], w)]
        else:
            go = {
                k: (cpp if track[:3] == "cpp" else rust if track[:4] == "rust" else python)(
                    track, k, tmp, opt
                )
                for k in KERNELS
            }
            for k, s, d, a, x, full, w in runs:
                go[k](a, x, full, d)
                wrong += [(k, n) for n in compare(a, full, w)]
        print(
            f"{track}: "
            + (f"WRONG {sorted(set(wrong))}" if wrong else f"{len(KERNELS)} kernels ok")
            + (f"; source rules reject {rejected}" if rejected else "")
        )
        bad += bool(wrong or rejected)
    if opt.cubecl:
        bad += cubecl_check(tmp, opt)
    shutil.rmtree(tmp, ignore_errors=True)
    raise SystemExit(bool(bad))


if __name__ == "__main__":
    main()
