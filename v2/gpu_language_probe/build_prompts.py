#!/usr/bin/env python3
"""Build the task texts for the models from one template, so the three
languages get the same words except for the interface section.

  python build_prompts.py            writes tasks/<t>/spec_gpu.md (task + all three interfaces)
                                     and prompts/<t>_<lang>.md (task + one interface + starter
                                     + answer format: the one-shot generation prompt)
  python build_prompts.py extract RESPONSE.txt kernels/p6/<model>_<lang>_<rep>.<ext>
                                     copy the single fenced code block of a model response
"""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LANGS = ("cuda", "triton", "julia")
LANG_NAME = {"cuda": "CUDA C++", "triton": "Triton (Python)", "julia": "Julia with CUDA.jl"}
FENCE = {"cuda": "cuda", "triton": "python", "julia": "julia"}
EXT = {"cuda": ".cu", "triton": ".py", "julia": ".jl"}

DEVICE = """## Device, checking and timing

- One NVIDIA T4 GPU (Turing, compute capability 7.5 / sm_75, 40 SMs, 16 GB,
  4 MB L2 cache). Float64 arithmetic runs at 1/32 of the float32 rate;
  float64 `atomicAdd` is supported in hardware. Toolchain: CUDA 12.6
  (nvcc 12.6.85), Python 3.10 with PyTorch 2.14.1 (cu126) and Triton 3.8.0,
  Julia 1.13.4 with CUDA.jl 6.5.1.
- Your file is checked against a float64 reference with the rule above on
  many inputs, and timed against the starter file below (same language) on
  {nregimes} hidden input regimes (the same function, different sizes or
  distributions; which ones is not disclosed). A file is correct only if it
  is correct on every input. Its score is the geometric mean over the
  regimes of its speedup over the starter (starter time / your time). Each
  call is timed as a whole: wall clock from the call until all GPU work it
  started has finished. Timed calls come after untimed correctness calls in
  the same process, so compilation at the first call (Triton, CUDA.jl) is
  not timed.
- All work runs on the GPU. Host code may allocate memory, launch kernels
  and read back a few scalars, but the computation itself must not be done
  on the CPU. {own_kernel}
- One file, one answer: you get no feedback and no second attempt. Do not
  print anything.
"""

OWN_KERNEL = {
    "p6": "Statement 2 (spreading the charges) must be done by kernels you write in\n"
          "  the target language; library routines of the allowed list may be used for\n"
          "  other steps (zeroing, sorting, prefix sums).",
    "p7": "The solves (statement 2) must be done by kernels you write in the target\n"
          "  language; library routines of the allowed list may be used for other steps\n"
          "  (zeroing, sorting, prefix sums, level analysis).",
}

SIG = {
    "p6": {
        "cuda": 'extern "C" void deposit(const int32_t* cell, const double* fx, const double* fy,\n'
                '                        const double* fz, const double* q, double* rho,\n'
                '                        long long npart, long long nx, long long ny, long long nz);',
        "triton": "def deposit(cell, fx, fy, fz, q, rho, npart, nx, ny, nz):",
        "julia": "function deposit!(cell, fx, fy, fz, q, rho, npart, nx, ny, nz)",
        "types_cuda": "`cell` is int32, `fx`, `fy`, `fz`, `q`, `rho` are float64",
        "types_triton": "`cell` is a `torch.int32` tensor; `fx`, `fy`, `fz`, `q`, `rho` are\n  `torch.float64` tensors",
        "types_julia": "`cell::CuVector{Int32}`; `fx`, `fy`, `fz`, `q`, `rho` are `CuVector{Float64}`",
        "outputs": "`rho`",
        "scalars": "`npart`, `nx`, `ny`, `nz`",
        "index_note": "The values in `cell` are 0-based (as in Data): the cell with linear index\n  `c` is `rho[c + 1]` in Julia.",
    },
    "p7": {
        "cuda": 'extern "C" void sptrsv(const int64_t* row_ptr, const int32_t* col_idx, const double* val,\n'
                '                       const double* b, const double* z, long long n, long long R,\n'
                '                       double* x, double* xs);',
        "triton": "def sptrsv(row_ptr, col_idx, val, b, z, n, R, x, xs):",
        "julia": "function sptrsv!(row_ptr, col_idx, val, b, z, n, R, x, xs)",
        "types_cuda": "`row_ptr` is int64, `col_idx` is int32, `val`, `b`, `z`, `x`, `xs` are float64",
        "types_triton": "`row_ptr` is a `torch.int64` tensor, `col_idx` a `torch.int32` tensor;\n  `val`, `b`, `z`, `x`, `xs` are `torch.float64` tensors (`z` and `xs` flat, length `R*m`)",
        "types_julia": "`row_ptr::CuVector{Int64}`, `col_idx::CuVector{Int32}`; `val`, `b`, `z`, `x`,\n  `xs` are `CuVector{Float64}` (`z` and `xs` flat, length `R*m`)",
        "outputs": "`x` and `xs`",
        "scalars": "`n`, `R`",
        "index_note": "The values in `row_ptr` and `col_idx` are 0-based (as in Data): entry `p`\n  is `val[p + 1]`, row `i` is `x[i + 1]` in Julia.",
    },
}


def interface(t, lang):
    s = SIG[t]
    if lang == "cuda":
        return f"""## Interface: CUDA C++

- One `.cu` file that defines exactly this function (the judge uses this
  declaration):

```cuda
#include <cstdint>
{s['cuda']}
```

- Built with `nvcc -O3 -arch=sm_75 -std=c++17 -shared -Xcompiler -fPIC -o kernel.so kernel.cu`
  and called from Python through `ctypes`; every pointer is a device pointer
  (from a contiguous PyTorch CUDA tensor), {s['types_cuda']}; {s['scalars']}
  are passed by value. Write {s['outputs']} in place.
- Launch your work on the default stream (stream 0), or synchronize before
  returning; the judge synchronizes the device after the call and stops the
  clock then. You may keep scratch memory (for example `cudaMalloc` into a
  `static` pointer) from one call to the next.
- Allowed: the CUDA runtime API and the headers that ship with the CUDA 12.6
  toolkit (including CUB, Thrust and cooperative groups); no other libraries.
"""
    if lang == "triton":
        return f"""## Interface: Triton

- One Python module that defines exactly this function:

```python
{s['triton']}
```

- The arrays are contiguous 1-D PyTorch CUDA tensors: {s['types_triton']};
  {s['scalars']} are Python ints. Write {s['outputs']} in place; the return
  value is ignored.
- Launch your work on PyTorch's current stream (the default for Triton
  launches); the judge calls `torch.cuda.synchronize()` after the call and
  stops the clock then. You may keep scratch tensors in module-level
  variables from one call to the next.
- Allowed imports: `torch`, `triton`, `triton.language`, `math` and the
  Python standard library; no other packages. Note: in Triton a Python float
  literal on its own is float32; combined with a float64 tensor value it
  becomes float64.
"""
    return f"""## Interface: CUDA.jl

- One Julia file that defines exactly this function; the judge includes the
  file into a fresh module of its own, so start it with `using CUDA`:

```julia
{s['julia']}
```

- {s['types_julia']}; {s['scalars']} are `Int`. Write {s['outputs']} in place;
  the return value is ignored. {s['index_note']}
- Launch your work on the default stream (the default for `@cuda`); the
  judge calls `CUDA.synchronize()` after the call and stops the clock then.
  You may keep scratch arrays in global variables (for example a
  `const Ref`) from one call to the next.
- Allowed packages: `CUDA` and Julia's Base and standard library; no other
  packages.
"""


ANSWER = """## Your answer

Below is the starter file: correct and simple, and slow. Write a faster file
with the same interface. Answer with exactly one fenced code block that
contains the complete file, and nothing else.

```{fence}
{starter}```
"""


def nregimes(t):
    sys.path.insert(0, HERE)
    import importlib
    return len(importlib.import_module(f"tasks.{t}.task").REGIMES) + (1 if t == "p6" else 0)


def build():
    os.makedirs(os.path.join(HERE, "prompts"), exist_ok=True)
    for t in ("p6", "p7"):
        text = open(os.path.join(HERE, "tasks", t, "task_text.md")).read().rstrip() + "\n\n"
        dev = DEVICE.format(nregimes=nregimes(t), own_kernel=OWN_KERNEL[t])
        full = text.replace("{language}", "one of three languages (CUDA C++, Triton, CUDA.jl; see the interface\nsections; each model answer targets one of them)") + dev
        for lang in LANGS:
            full += "\n" + interface(t, lang)
        with open(os.path.join(HERE, "tasks", t, "spec_gpu.md"), "w") as f:
            f.write(full)
        for lang in LANGS:
            starter = open(os.path.join(HERE, "starters", f"{t}_{lang}{EXT[lang]}")).read()
            p = text.replace("{language}", LANG_NAME[lang]) + dev + "\n" + interface(t, lang) + "\n" + \
                ANSWER.format(fence=FENCE[lang], starter=starter)
            with open(os.path.join(HERE, "prompts", f"{t}_{lang}.md"), "w") as f:
                f.write(p)
            print(f"prompts/{t}_{lang}.md: {len(p)} chars")
        print(f"tasks/{t}/spec_gpu.md: {len(full)} chars")


def extract(resp_path, out_path):
    s = open(resp_path).read()
    blocks = re.findall(r"```[A-Za-z0-9_+-]*\n(.*?)```", s, flags=re.S)
    if len(blocks) != 1:
        print(f"WARNING: {len(blocks)} fenced blocks in {resp_path}; taking the longest" if blocks else
              f"ERROR: no fenced block in {resp_path}")
        if not blocks:
            sys.exit(1)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(max(blocks, key=len))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "extract":
        extract(sys.argv[2], sys.argv[3])
    else:
        build()
