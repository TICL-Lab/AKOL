#!/usr/bin/env python3
"""Write the naive starting version of every kernel in every track from templates/starters.py. `--check` compares only.
(gemm is written by hand.) Each track gets the same algorithm, so agents start from the same point in every language."""

import ast
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "judge"))
import wrap

SRC = (HERE / "templates/starters.py").read_text()
TREE = {f.name: f for f in ast.parse(SRC).body if isinstance(f, ast.FunctionDef)}
KERNELS = [k for k in sorted(wrap.LENGTHS) if k != "gemm"]
ARR = {
    "f8": ("f64", 0),
    "f8w": ("f64", 1),
    "i8": ("i64", 0),
    "i8w": ("i64", 1),
    "i4": ("i32", 0),
    "i4w": ("i32", 1),
}
PREC = {ast.Mult: 2, ast.Div: 2, ast.FloorDiv: 2, ast.Add: 1, ast.Sub: 1}
OP = {ast.Mult: "*", ast.Div: "/", ast.FloorDiv: "/", ast.Add: "+", ast.Sub: "-"}
CMP = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}


class K:
    """One parsed kernel."""

    def __init__(s, f):
        s.name = f.name
        s.body = f.body
        s.scalar = bool(f.decorator_list)
        p = [(a.arg, a.annotation and a.annotation.id) for a in f.args.args]
        s.grid = [n for n, t in p if not t]
        s.params = [(n, t) for n, t in p if t]
        s.arrays = {n: ARR[t] for n, t in s.params if t in ARR}
        s.types = {**{n: "i64" for n in s.grid}, **{n: t for n, t in s.params if t not in ARR}}
        s.mut = set()
        s.vec = set() if s.scalar else {s.grid[-1]}
        for n in ast.walk(f):
            if isinstance(n, ast.AnnAssign):
                s.types[n.target.id] = n.annotation.id
            if isinstance(n, ast.For):
                s.types[n.target.id] = "i64"
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
                s.mut.add(n.targets[0].id)
        for _ in range(9):  # values that differ between neighbouring threads
            for n in ast.walk(f):
                if isinstance(n, (ast.AnnAssign, ast.Assign)) and s.isvec(n.value):
                    t = n.target if isinstance(n, ast.AnnAssign) else n.targets[0]
                    if isinstance(t, ast.Name):
                        s.vec.add(t.id)

    def isvec(s, e):
        return any(isinstance(n, ast.Name) and n.id in s.vec for n in ast.walk(e))


class C:
    """CUDA C++, and the parts other tracks share. `x` prints an expression, `block` a statement list."""

    ty = {"f64": "double", "i64": "int64_t", "i32": "int32_t"}
    end = ";"
    casts = {}
    maxf = "max"
    host = False
    tab = "    "
    float_ops = True

    def lit(s, v):
        return repr(v)

    def index(s, a, i):
        return f"{a}[{s.x(i)}]"

    def cast(s, t, e):
        return f"({s.ty[t]}){s.x(e, 9)}"

    def where(s, c, a, b):
        return f"({s.x(c)} ? {s.x(a)} : {s.x(b)})"

    def fdiv(s):
        return "/"

    def maxi(s, a, b):
        return f"{s.maxf}({s.x(a)}, {s.x(b)})"

    def fn(s, n, a):
        return f"{n}({', '.join(s.x(i) for i in a)})"

    def x(s, e, outer=0):
        if isinstance(e, ast.Name):
            return e.id
        if isinstance(e, ast.Constant):
            return s.lit(e.value)
        if isinstance(e, ast.UnaryOp):
            return (lambda t: f"({t})" if outer > 1 else t)("-" + s.x(e.operand, 3))
        if isinstance(e, ast.BinOp):
            p = PREC[type(e.op)]
            o = s.fdiv() if isinstance(e.op, ast.FloorDiv) else OP[type(e.op)]
            t = f"{s.x(e.left, p)} {o} {s.x(e.right, p + (0 if isinstance(e.op, (ast.Add, ast.Mult)) and not isinstance(e.right, ast.BinOp) else 1))}"
            return f"({t})" if p < outer else t
        if isinstance(e, ast.Compare):
            return f"{s.x(e.left)} {CMP[type(e.ops[0])]} {s.x(e.comparators[0])}"
        if isinstance(e, ast.Subscript):
            return s.index(e.value.id, e.slice)
        n = e.func.id
        return (
            s.cast(n, e.args[0])
            if n in s.ty
            else s.where(*e.args)
            if n == "where"
            else s.maxi(*e.args)
            if n == "max"
            else s.fn(n, e.args)
        )

    def declare(s, n, t, v):
        return f"{'' if n in s.k.mut else 'const '}{s.ty[t]} {n} = {s.x(v)};"

    def store(s, a, i, v):
        return f"{s.index(a, i)} = {s.x(v)}{s.end}"

    def assign(s, n, v):
        return f"{n} = {s.x(v)}{s.end}"

    def loop(s, v, a, b):
        return f"for (int64_t {v} = {s.x(a)}; {v} < {s.x(b)}; {v}++) {{"

    def cond(s, c):
        return f"if ({s.x(c)}) {{"

    close = "}"
    other = "} else {"

    def block(s, body, d):
        o = []
        I = s.tab * d
        for n in body:
            if isinstance(n, ast.AnnAssign):
                o.append(I + s.declare(n.target.id, n.annotation.id, n.value))
            elif isinstance(n, ast.Assign):
                t = n.targets[0]
                if isinstance(t, ast.Subscript):
                    o.append(I + s.store(t.value.id, t.slice, n.value))
                elif isinstance(n.value, ast.Call) and n.value.func.id == "alloc":
                    s.scratch.append((t.id, n.value.args[0].id))
                    s.lens[t.id] = n.value.args[1]
                    o.append(I + s.alloc(t.id, n.value.args[0].id, n.value.args[1]))
                elif s.host:
                    o.append(I + s.hostvar(t.id, n.value))
                else:
                    o.append(I + s.assign(t.id, n.value))
            elif isinstance(n, ast.For):
                o += [I + s.loop(n.target.id, *n.iter.args), *s.block(n.body, d + 1)] + (
                    [I + s.close] if s.close else []
                )
            elif isinstance(n, ast.If):
                o += (
                    [I + s.cond(n.test), *s.block(n.body, d + 1)]
                    + ([I + s.other, *s.block(n.orelse, d + 1)] if n.orelse else [])
                    + ([I + s.close] if s.close else [])
                )
            elif isinstance(n, ast.Expr):
                c = n.value.args
                o += [I + t for t in s.launch(K(TREE[c[0].id]), c[1].elts, c[2:])]
        return o

    # --- whole files
    head = "#include <cstdint>\n"

    def bounds(s):
        return ["n" + g for g in s.k.grid] if s.k.grid != ["one"] else []

    def kernel(s):
        k = s.k
        P = [
            f"{'' if ARR[t][1] else 'const '}{s.ty[ARR[t][0]]} *{n}"
            if t in ARR
            else f"{s.ty[t]} {n}"
            for n, t in k.params
        ] + [f"int64_t {b}" for b in s.bounds()]
        g = k.grid
        ids = (
            []
            if g == ["one"]
            else [f"    const int64_t {g[-1]} = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;"]
            + (
                [f"    const int64_t {g[0]} = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;"]
                if len(g) == 2
                else []
            )
        )
        guard = [f"    if ({' || '.join(f'{a} >= n{a}' for a in g)}) return;"] if ids else []
        return "\n".join(
            [f"__global__ void {k.name}({', '.join(P)}) {{", *ids, *guard, *s.block(k.body, 1), "}"]
        )

    def hostvar(s, n, v):
        return f"const {'double' if s.isf(v) else 'int64_t'} {n} = {s.x(v)};"

    def isf(s, v):
        return any(
            isinstance(n, ast.Constant)
            and isinstance(n.value, float)
            or isinstance(n, ast.Call)
            and n.func.id in ("exp", "pow")
            or isinstance(n, ast.Name)
            and n.id in s.floats
            for n in ast.walk(v)
        ) and (s.floats.add(s.cur) or True)

    def alloc(s, n, t, l):
        return f"{s.ty[t]} *{n};\n    cudaMalloc(&{n}, {s.x(l, 2)} * sizeof({s.ty[t]}));"

    def launch(s, k, dims, args):
        d = [s.x(e, 1) for e in dims]
        A = ", ".join([s.x(a) for a in args] + ([] if k.grid == ["one"] else d))
        shape = (
            "1, 1"
            if k.grid == ["one"]
            else f"({d[0]} + 255) / 256, 256"
            if len(d) == 1
            else f"dim3(({d[1]} + 15) / 16, ({d[0]} + 15) / 16), dim3(16, 16)"
        )
        return [f"{k.name}<<<{shape}>>>({A});"]

    def entry(s):
        return f'extern "C" void {s.abi["symbol"]}({wrap.prompt_args(s.abi["head"])["ARGS_C"]}) {{'

    def finish(s):
        return [f"    cudaFree({n});" for n, _ in s.scratch] + ["}"]

    def file(s, name):
        s.abi = wrap.abi(name)
        h = TREE[name]
        s.scratch = []
        s.lens = {}
        s.floats = {n for n, t, p in s.abi["args"] if t == "f64" and not p}
        used = []
        for n in ast.walk(h):
            if isinstance(n, ast.Call) and n.func.id == "launch" and n.args[0].id not in used:
                used.append(n.args[0].id)
        s.used = used
        o = [s.head]
        note = (
            SRC[: SRC.index(f"def {used[0]}(")]
            .rsplit("# --- ", 1)[1]
            .split("\n")[0]
            .split(": ", 1)[1]
        )
        o.append(s.comment(note[0].upper() + note[1:]))
        s.host = False
        for u in used:
            s.k = K(TREE[u])
            o.append(s.kernel() + "\n")
        s.host = True
        s.k = None
        body = []
        for st in h.body:
            s.cur = st.targets[0].id if isinstance(st, ast.Assign) else ""
            body += s.block([st], 1)
        return (
            "\n".join(o)
            + "\n"
            + "\n".join([s.entry().lstrip("\n"), *s.prepare(), *body, *s.finish()])
            + "\n"
        )

    def comment(s, t):
        return "// " + t

    def prepare(s):
        return []


class Kokkos(C):
    head = "#include <Kokkos_Core.hpp>\n#include <cstdint>\n"
    maxf = "Kokkos::max"

    def fn(s, n, a):
        return f"Kokkos::{n}({', '.join(s.x(i) for i in a)})"

    def kernel(s):
        k = s.k
        P = [
            f"{'' if ARR[t][1] else 'const '}{s.ty[ARR[t][0]]} *{n}"
            if t in ARR
            else f"{s.ty[t]} {n}"
            for n, t in k.params
        ] + [f"int64_t {b}" for b in s.bounds()]
        g = k.grid
        pol = (
            "Kokkos::RangePolicy<Kokkos::Cuda>(0, " + ("1" if g == ["one"] else f"n{g[0]}") + ")"
            if len(g) == 1
            else f"Kokkos::MDRangePolicy<Kokkos::Cuda, Kokkos::Rank<2>>({{0, 0}}, {{n{g[0]}, n{g[1]}}})"
        )
        return "\n".join(
            [
                f"static void {k.name}({', '.join(P)}) {{",
                f'    Kokkos::parallel_for("{k.name}", {pol}, KOKKOS_LAMBDA({", ".join("const int64_t" + ("" if a == "one" else " " + a) for a in g)}) {{',
                *s.block(k.body, 2),
                "    });",
                "}",
            ]
        )

    def alloc(s, n, t, l):
        return f"{s.ty[t]} *{n} = ({s.ty[t]} *)Kokkos::kokkos_malloc<Kokkos::CudaSpace>({s.x(l, 2)} * sizeof({s.ty[t]}));"

    def launch(s, k, dims, args):
        return [
            f"{k.name}({', '.join([s.x(a) for a in args] + ([] if k.grid == ['one'] else [s.x(e) for e in dims]))});"
        ]

    def finish(s):
        return (
            (["    Kokkos::fence();"] if s.scratch else [])
            + [f"    Kokkos::kokkos_free<Kokkos::CudaSpace>({n});" for n, _ in s.scratch]
            + ["}"]
        )


class Julia(C):
    ty = {"f64": "Float64", "i64": "Int64", "i32": "Int32"}
    end = ""
    close = "end"
    other = "else"
    head = "using CUDA\n"

    def index(s, a, i):
        if isinstance(i, ast.Constant):
            return f"{a}[{i.value + 1}]"
        t = s.x(i)
        return f"{a}[{t[:-4] if t.endswith(' - 1') else t[:-1] + '2' if t.endswith(' + 1') else t + ' + 1'}]"

    def cast(s, t, e):
        return (
            f"{s.x(e)} % Int32"
            if t == "i32"
            else f"unsafe_trunc(Int64, {s.x(e)})"
            if t == "i64" and s.k and not any(isinstance(n, ast.Subscript) for n in ast.walk(e))
            else f"{s.ty[t]}({s.x(e)})"
        )

    def where(s, c, a, b):
        return f"ifelse({s.x(c)}, {s.x(a)}, {s.x(b)})"

    def fdiv(s):
        return "÷"

    def fn(s, n, a):
        return f"{s.x(a[0])}^({s.x(a[1])})" if n == "pow" else C.fn(s, n, a)

    def declare(s, n, t, v):
        return f"{n} = {s.x(v)}"

    def loop(s, v, a, b):
        return f"for {v} in {s.x(a)}:{s.x(b)}-1"

    def cond(s, c):
        return f"if {s.x(c)}"

    def comment(s, t):
        return "# " + t

    def kernel(s):
        k = s.k
        g = k.grid
        ids = (
            []
            if g == ["one"]
            else [f"    {g[-1]} = Int64((blockIdx().x - 1) * blockDim().x + threadIdx().x - 1)"]
            + (
                [f"    {g[0]} = Int64((blockIdx().y - 1) * blockDim().y + threadIdx().y - 1)"]
                if len(g) == 2
                else []
            )
        )
        return "\n".join(
            [
                f"function {k.name}({', '.join([n for n, _ in k.params] + s.bounds())})",
                *ids,
                *([f"    ({' || '.join(f'{a} >= n{a}' for a in g)}) && return"] if ids else []),
                "    @inbounds begin",
                *s.block(k.body, 2),
                "    end",
                "    return",
                "end",
            ]
        )

    def hostvar(s, n, v):
        return f"{n} = {s.x(v)}"

    def alloc(s, n, t, l):
        return f"{n} = CuArray{{{s.ty[t]}}}(undef, {s.x(l)})"

    def launch(s, k, dims, args):
        d = [s.x(e) for e in dims]
        A = ", ".join([s.x(a) for a in args] + ([] if k.grid == ["one"] else d))
        return [
            f"@cuda threads={'1 blocks=1' if k.grid == ['one'] else f'256 blocks=cld({d[0]}, 256)' if len(d) == 1 else f'(16, 16) blocks=(cld({d[1]}, 16), cld({d[0]}, 16))'} {k.name}({A})"
        ]

    def entry(s):
        return f"function {s.abi['symbol']}!({wrap.prompt_args(s.abi['head'])['ARGS_JL']})"

    def finish(s):
        return [f"    CUDA.unsafe_free!({n})" for n, _ in s.scratch] + ["    return", "end"]


class KA(Julia):
    head = "using CUDA, KernelAbstractions\n"

    def kernel(s):
        k = s.k
        g = k.grid
        ids = (
            []
            if g == ["one"]
            else [f"    {g[0]} = @index(Global, Linear) - 1"]
            if len(g) == 1
            else [
                f"    {g[1]}1, {g[0]}1 = @index(Global, NTuple)",
                f"    {g[0]}, {g[1]} = {g[0]}1 - 1, {g[1]}1 - 1",
            ]
        )
        return "\n".join(
            [
                f"@kernel function {k.name}({', '.join(n if t not in ARR or ARR[t][1] else f'@Const({n})' for n, t in k.params)})",
                *ids,
                "    @inbounds begin",
                *s.block(k.body, 2),
                "    end",
                "end",
            ]
        )

    def prepare(s):
        return ["    backend = CUDABackend()"]

    def alloc(s, n, t, l):
        return f"{n} = KernelAbstractions.allocate(backend, {s.ty[t]}, {s.x(l)})"

    def launch(s, k, dims, args):
        d = [s.x(e) for e in dims]
        return [
            f"{k.name}(backend, {'256' if len(d) == 1 else '(16, 16)'})({', '.join(s.x(a) for a in args)}; ndrange={d[0] if len(d) == 1 else f'({d[1]}, {d[0]})'})"
        ]

    def finish(s):
        return [f"    KernelAbstractions.unsafe_free!({n})" for n, _ in s.scratch] + [
            "    return",
            "end",
        ]


class Py(C):
    end = ""
    close = ""
    other = "else:"

    def loop(s, v, a, b):
        return (
            f"for {v} in range({s.x(a)}, {s.x(b)}):"
            if not (isinstance(a, ast.Constant) and a.value == 0)
            else f"for {v} in range({s.x(b)}):"
        )

    def cond(s, c):
        return f"if {s.x(c)}:"

    def comment(s, t):
        return "# " + t

    def fdiv(s):
        return "//"

    def hostvar(s, n, v):
        return f"{n} = {s.x(v)}"

    def fn(s, n, a):
        return f"{s.x(a[0], 9)} ** {s.x(a[1], 3)}" if n == "pow" else f"math.{n}({s.x(a[0])})"

    def finish(s):
        return []

    def entry(s):
        a = s.abi
        sizes = [
            f"    {n} = {e}"
            for n, e in a["derive"].items()
            if any(
                isinstance(x, ast.Name) and x.id == n
                for x in ast.walk(ast.Module(TREE[a["kernel"]].body, []))
            )
        ]
        return "\n".join(
            [
                f"\ndef {a['pyname']}({', '.join(a['pyargs'].split())}):",
                *sizes,
                *s.wrapped([(n, t) for n, t, p in a["args"] if p]),
            ]
        )

    def file(s, name):
        t = C.file(s, name)
        return ("import math\n\n" if "math." in t else "") + t


class Warp(Py):
    ty = {"f64": "wp.float64", "i64": "wp.int32", "i32": "wp.int32"}
    store_ty = {"f64": "wp.float64", "i64": "wp.int64", "i32": "wp.int32"}
    maxf = "wp.max"
    head = "import warp as wp\n\nwp.init()\n"

    def lit(s, v):
        return repr(v) if s.host or isinstance(v, int) else f"wp.float64({v!r})"

    def index(s, a, i):
        t = f"{a}[{s.x(i)}]"
        return f"wp.int32({t})" if s.k.arrays[a][0] == "i64" else t

    def cast(s, t, e):
        return f"{s.ty[t]}({s.x(e)})"

    def where(s, c, a, b):
        return f"wp.where({s.x(c)}, {s.x(a)}, {s.x(b)})"

    def fn(s, n, a):
        return f"wp.{n}({s.x(a[0])})" if not s.host else Py.fn(s, n, a)

    def declare(s, n, t, v):
        return f"{n} = {'int' if n in s.k.mut and t != 'f64' else 'float' if 0 else ''}{f'({s.x(v)})' if n in s.k.mut and t != 'f64' else s.x(v)}"

    def store(s, a, i, v):
        return f"{a}[{s.x(i)}] = " + (
            f"wp.int64({s.x(v)})" if s.k.arrays[a][0] == "i64" else s.x(v)
        )

    def kernel(s):
        k = s.k
        g = k.grid
        P = [
            f"{n}: " + (f"wp.array(dtype={s.store_ty[ARR[t][0]]})" if t in ARR else s.ty[t])
            for n, t in k.params
        ]
        return "\n".join(
            [
                "@wp.kernel",
                f"def {k.name}({', '.join(P)}):",
                *([] if g == ["one"] else [f"    {', '.join(g)} = wp.tid()"]),
                *s.block(k.body, 1),
            ]
        )

    def wrapped(s, a):
        return [
            f'    {n} = wp.array(ptr={n}.data.ptr, shape={n}.size, dtype={s.store_ty[t]}, device="cuda:0")'
            for n, t in a
        ]

    def alloc(s, n, t, l):
        return f'{n} = wp.empty({s.x(l)}, dtype={s.store_ty[t]}, device="cuda:0")'

    def launch(s, k, dims, args):
        d = [s.x(e) for e in dims]
        return [
            f'wp.launch({k.name}, dim={d[0] if len(d) == 1 else "(" + ", ".join(d) + ")"}, inputs=[{", ".join(s.x(a) for a in args)}], device="cuda:0")'
        ]


class Triton(Py):
    ty = {"f64": "tl.float64", "i64": "tl.int64", "i32": "tl.int32"}
    maxf = "tl.maximum"
    head = "import torch\nimport triton\nimport triton.language as tl\n"

    def ptr(s, a, i):
        return a if isinstance(i, ast.Constant) and i.value == 0 else f"{a} + {s.x(i, 1)}"

    def index(s, a, i):
        return f"tl.load({s.ptr(a, i)}" + (", mask=inside, other=0)" if s.k.isvec(i) else ")")

    def cast(s, t, e):
        return f"{s.x(e, 9) if not isinstance(e, ast.Call) else s.x(e)}.to({s.ty[t]})"

    def where(s, c, a, b):
        return f"tl.where({s.x(c)}, {s.x(a)}, {s.x(b)})"

    def fn(s, n, a):
        return f"tl.{n}({s.x(a[0])})" if not s.host else Py.fn(s, n, a)

    def declare(s, n, t, v):
        shape = "()" if s.k.scalar or n not in s.k.vec else "[BLOCK]"
        return f"{n} = " + (
            s.x(v)
            if not isinstance(v, ast.Constant)
            else f"tl.zeros({shape}, dtype={s.ty[t]})"
            if v.value == 0
            else f"tl.full({shape}, {v.value!r}, {s.ty[t]})"
        )

    def assign(s, n, v):
        return (
            s.declare(n, s.k.types[n], v) if isinstance(v, ast.Constant) else C.assign(s, n, v)
        )  # keeps the type

    def store(s, a, i, v):
        return f"tl.store({s.ptr(a, i)}, {s.x(v)}" + (", mask=inside)" if s.k.isvec(i) else ")")

    def kernel(s):
        k = s.k
        g = k.grid
        v = not k.scalar
        P = [n if t in ARR else f"{n}: {s.ty[t]}" for n, t in k.params] + (
            [f"n{g[-1]}: tl.int64", "BLOCK: tl.constexpr"] if v else []
        )
        ids = (
            []
            if g == ["one"]
            else ([f"    {g[0]} = tl.program_id(1).to(tl.int64)"] if len(g) == 2 else [])
            + (
                [
                    f"    {g[-1]} = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)",
                    f"    inside = {g[-1]} < n{g[-1]}",
                ]
                if v
                else [f"    {g[-1]} = tl.program_id(0).to(tl.int64)"]
            )
        )
        return "\n".join(
            ["@triton.jit", f"def {k.name}({', '.join(P)}):", *ids, *s.block(k.body, 1)]
        )

    def wrapped(s, a):
        return [
            f"    {', '.join(n for n, _ in a)} = (torch.as_tensor(x) for x in ({', '.join(n for n, _ in a)}))"
        ]

    def alloc(s, n, t, l):
        return f'{n} = torch.empty({s.x(l)}, dtype=torch.{ {"f64": "float64", "i64": "int64", "i32": "int32"}[t] }, device="cuda")'

    def launch(s, k, dims, args):
        d = [s.x(e) for e in dims]
        A = ", ".join(s.x(a) for a in args)
        if k.scalar:
            return [f"{k.name}[({d[0]},)]({A}, num_warps=1, num_stages=1)"]
        b = f"triton.cdiv({d[-1]}, 128)"
        return [
            f"{k.name}[({b}{', ' + d[0] if len(d) == 2 else ','})]({A}, {d[-1]}, BLOCK=128, num_stages=1)"
        ]


class RustCuda(C):
    ty = {"f64": "f64", "i64": "i64", "i32": "i32"}
    head = "#![allow(non_snake_case)]\nuse cuda_std::prelude::*;\n"

    def lit(s, v):
        return repr(v)

    def idx(s, i):
        return (
            s.x(i)
            if isinstance(i, ast.Constant)
            else f"{i.id} as usize"
            if isinstance(i, ast.Name)
            else f"({s.x(i)}) as usize"
        )

    def index(s, a, i):
        return f"*{a}.add({s.idx(i)})"

    def cast(s, t, e):
        return (
            f"{s.x(e, 9) if not isinstance(e, ast.Subscript) else '(' + s.x(e) + ')'} as {s.ty[t]}"
        )

    def where(s, c, a, b):
        return f"(if {s.x(c)} {{ {s.x(a)} }} else {{ {s.x(b)} }})"

    def maxi(s, a, b):
        t = s.x(a)
        return f"{t if t.isidentifier() or t[0] != '*' else '(' + t + ')'}.max({s.x(b)})"

    def fn(s, n, a):
        return (
            f"{s.x(a[0], 9) if not s.host or not isinstance(a[0], ast.Constant) else s.x(a[0]) + 'f64'}.{n if n != 'pow' else 'powf'}({s.x(a[1]) if len(a) > 1 else ''})"
            if not isinstance(a[0], ast.UnaryOp) and not isinstance(a[0], ast.BinOp)
            else f"({s.x(a[0])}).{n}()"
        )

    def declare(s, n, t, v):
        return f"let {'mut ' if n in s.k.mut else ''}{n}: {t} = {s.x(v)};"

    def loop(s, v, a, b):
        return f"for {'_' if v in ('t', 'probe') else ''}{v} in {s.x(a)}..{s.x(b, 1) if not isinstance(b, ast.BinOp) else '(' + s.x(b) + ')'} {{".replace(
            "(", "(", 1
        )

    def cond(s, c):
        return f"if {s.x(c)} {{"

    ids_x = "(thread::block_idx_{0}() * thread::block_dim_{0}() + thread::thread_idx_{0}()) as i64"

    def kernel(s):
        k = s.k
        g = k.grid
        P = [
            f"{n}: {'*mut' if ARR[t][1] else '*const'} {ARR[t][0]}" if t in ARR else f"{n}: {t}"
            for n, t in k.params
        ] + [f"{b}: i64" for b in s.bounds()]
        one = g == ["one"]
        ids = (
            []
            if one
            else [f"    let {g[-1]} = {s.ids_x.format('x')};"]
            + ([f"    let {g[0]} = {s.ids_x.format('y')};"] if len(g) == 2 else [])
        )
        body = s.block(k.body, 1 if one else 2)
        return "\n".join(
            [
                "#[kernel]",
                "#[allow(improper_ctypes_definitions)]",
                f"pub unsafe fn {k.name}({', '.join(P)}) {{",
                *ids,
                *([] if one else [f"    if {' && '.join(f'{a} < n{a}' for a in g)} {{"]),
                *body,
                *([] if one else ["    }"]),
                "}",
            ]
        )

    def hostvar(s, n, v):
        return f"let {n}{': i64' if not s.isf(v) else ''} = {s.x(v)};"

    def alloc(s, n, t, l):
        return f"let {n} = DeviceBuffer::<{t}>::uninitialized(({s.x(l)}) as usize).unwrap();"

    def launch(s, k, dims, args):
        S = {n for n, _ in s.scratch}
        d = [s.x(e, 1) for e in dims]
        one = k.grid == ["one"]
        A = ", ".join(
            [
                (
                    s.x(a) + ".as_device_ptr()"
                    if isinstance(a, ast.Name) and a.id in S
                    else s.x(a) + ("i64" if isinstance(a, ast.Constant) else "")
                )
                for a in args
            ]
            + ([] if one else d)
        )
        p = [e if e.isidentifier() else f"({e})" for e in d]
        shape = (
            "1, 1"
            if one
            else f"({p[0]} as u32).div_ceil(256), 256"
            if len(d) == 1
            else f"(({p[1]} as u32).div_ceil(16), ({p[0]} as u32).div_ceil(16), 1), (16, 16, 1)"
        )
        return [f"launch!({k.name}<<<{shape}, 0, stream>>>({A})).unwrap();"]

    def entry(s):
        return f'// The host half: launches the kernels. The file is compiled once for the GPU and once for the host.\n#[cfg(not(target_os = "cuda"))]\nmod host {{\n    use cust::prelude::*;\n\n    #[no_mangle]\n    pub unsafe extern "C" fn {s.abi["symbol"]}({wrap.prompt_args(s.abi["head"])["ARGS_RS"]}) {{'

    def prepare(s):
        return [
            "    let _ = (workspace, workspace_size);",
            "    let stream = Stream::new(StreamFlags::DEFAULT, None).unwrap();",
            *[f'    let {u} = crate::module().get_function("{u}").unwrap();' for u in s.used],
        ]

    def finish(s):
        return ["    stream.synchronize().unwrap();", "}", "}"]

    def file(s, name):
        t = C.file(s, name)
        t = (
            t.replace(
                "prelude::*;\n",
                'prelude::*;\n#[cfg(target_os = "cuda")]\nuse cuda_std::GpuFloat; // sqrt on the GPU\n',
                1,
            )
            if ".sqrt()" in t
            else t
        )
        a, b = t.split("    pub unsafe extern", 1)
        l = b.split("\n")
        return (
            a
            + "    pub unsafe extern"
            + "\n".join([l[0]] + ["    " + x if x else x for x in l[1:-2]] + l[-2:])
        )


class CubeCL(RustCuda):
    head = "#![allow(non_snake_case)]\nuse cubecl::{client::Client, prelude::*, server::Handle};\n"

    def index(s, a, i):
        return f"{a}[{s.idx(i)}]"

    def cast(s, t, e):
        return (
            RustCuda.cast(s, t, e) if not isinstance(e, ast.Subscript) else f"{s.x(e)} as {s.ty[t]}"
        )

    def where(s, c, a, b):
        return f"select({s.x(c)}, {s.x(a)}, {s.x(b)})"

    def declare(
        s, n, t, v
    ):  # CubeCL rejects a type next to a literal, and a plain `let mut a = b` would share b
        if isinstance(v, ast.Constant):
            return f"let mut {n} = {v.value!r}{t};"
        return f"let {'mut ' if n in s.k.mut else ''}{n}: {t} = {s.x(v)}{' + 0; // a copy' if isinstance(v, ast.Name) and v.id in s.k.mut else ';'}"

    ids_x = "(CUBE_POS_{0} * CUBE_DIM_{0} + UNIT_POS_{0}) as i64"

    def kernel(s):
        k = s.k
        X = s.ids_x
        s.ids_x = "{0}"
        t = RustCuda.kernel(s).split("\n")[2:]
        s.ids_x = X
        g = k.grid
        P = [
            f"{n}: &{'mut ' if ARR[t_][1] else ''}[{ARR[t_][0]}]" if t_ in ARR else f"{n}: {t_}"
            for n, t_ in k.params
        ] + [f"{b}: i64" for b in s.bounds()]
        t[0] = f"fn {k.name}({', '.join(P)}) {{"
        t = [
            l.replace("= x;", "= " + X.format("X") + ";").replace(
                "= y;", "= " + X.format("Y") + ";"
            )
            if l.startswith("    let ") and l.endswith(("= x;", "= y;"))
            else l
            for l in t
        ]
        return "\n".join(["#[cube(launch_unchecked)]", *t])

    def alloc(s, n, t, l):
        return f"let {n} = client.empty(({s.x(l)}) as usize * {wrap.SIZE[t]});"

    def launch(s, k, dims, args):
        S = {n for n, _ in s.scratch}
        H = {n for n, _, p in s.abi["args"] if p}
        L = wrap.cubecl_len(s.abi)
        d = [s.x(e, 1) for e in dims]
        one = k.grid == ["one"]
        p = [e if e.isidentifier() else f"({e})" for e in d]
        o = []
        for a in args:
            n = s.x(a)
            o.append(
                f"BufferArg::from_raw_parts({n}.clone(), ({s.x(s.lens[n]) if n in S else L[n].replace('*', ' * ').replace('+', ' + ')}) as usize)"
                if n in S | H
                else n
            )
        shape = "CubeCount::Static(1, 1, 1)", "CubeDim::new_3d(1, 1, 1)"
        if not one:
            shape = (
                (
                    f"CubeCount::Static(({p[0]} as u32).div_ceil(256), 1, 1)",
                    "CubeDim::new_3d(256, 1, 1)",
                )
                if len(d) == 1
                else (
                    f"CubeCount::Static(({p[1]} as u32).div_ceil(16), ({p[0]} as u32).div_ceil(16), 1)",
                    "CubeDim::new_3d(16, 16, 1)",
                )
            )
        return [
            f"{k.name}::launch_unchecked(",
            *["    " + x + "," for x in ("client", *shape, *o, *([] if one else d))],
            ");",
        ]

    def entry(s):
        return f"pub fn {s.abi['symbol']}(client: &Client, {wrap.prompt_args(s.abi['head'])['ARGS_CUBE']}) {{\n    unsafe {{"

    def prepare(s):
        return []

    def finish(s):
        return ["    }", "}"]

    def file(s, name):
        t = C.file(s, name)
        a, b = t.split("    unsafe {\n", 1)
        l = b.split("\n")
        return a + "    unsafe {\n" + "\n".join(["    " + x if x else x for x in l[:-3]] + l[-3:])


TRACKS = {
    "cpp_cuda": (C, "cu"),
    "cpp_kokkos": (Kokkos, "cpp"),
    "julia_cuda": (Julia, "jl"),
    "julia_ka": (KA, "jl"),
    "python_warp": (Warp, "py"),
    "python_triton": (Triton, "py"),
    "rust_cuda": (RustCuda, "rs"),
    "rust_cubecl": (CubeCL, "rs"),
}

if __name__ == "__main__":
    check = "--check" in sys.argv
    bad = []
    for k in KERNELS:
        for t, (c, ext) in TRACKS.items():
            f = HERE / k / t / f"candidate.{ext}"
            text = c().file(k)
            if check:
                bad += [] if f.exists() and f.read_text() == text else [str(f)]
            else:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(text)
    print(
        f"{len(KERNELS) * len(TRACKS)} starting versions",
        "OUT OF DATE: " + ", ".join(bad) if bad else "ok",
    )
    sys.exit(bool(bad))
