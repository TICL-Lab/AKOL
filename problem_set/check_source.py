#!/usr/bin/env python3
"""AKOL's own gate, on top of HPCAgent-Bench's: reject inline assembly, code loaded or compiled at run time, and,
in tracks whose library HPCAgent-Bench cannot inspect, clocks, sleeps, files, threads and processes.

  check_source.py <track> <file>     exit 0 if clean, 1 with the reasons otherwise
  check_source.py --self-test

A text check after removing comments. It catches plain use, not deliberate hiding, so flagged and top results still need reading."""
import re, sys
ANY = {r"\.(ptx|cubin|fatbin)\b": "loads a compiled GPU binary", r"\bcuModuleLoad|\bcuLink(Create|Add)": "loads GPU code at run time",
       r"\bnvrtc": "compiles GPU code at run time", r"\.version\s+\d+\.\d+[\s\\n]+\.target": "contains PTX text"}
CXX = {r"\b(__asm__|__asm|asm)\b\s*(volatile|__volatile__|goto|inline)?\s*[({]": "inline assembly", r"\b(cublas|cusolver|cusparse|cudss)\w*": "uses a library for the core operation"}
JL = {r"\bllvmcall\b": "inline LLVM IR", r"@asmcall\b": "inline assembly", r"\bCuModule\b": "loads GPU code at run time", r"\b(CUBLAS|CUSOLVER|CUSPARSE|LinearAlgebra|AcceleratedKernels)\b|\b(mul|ldiv|rdiv|lmul|rmul)!": "uses a library for the core operation"}
PY = {r"\bfunc_native\b|\bnative_snippet\b|native_func": "embeds native code", r"\b(torch|cupy|cp|np|numpy)\.(matmul|mm|bmm|mv|dot|vdot|einsum|tensordot|linalg|sparse|histc|bincount|histogram|baddbmm|addmm|addmv|addr|outer|ger|cumsum|sort|unique|fft|compile)\b|\bcupyx\b|\btl\.(dot|histogram)\b": "uses a library for the core operation", r"\bRawKernel\b|\bcompile_with_cache\b|\bcreate_program\b": "compiles CUDA source at run time"}
RS = {r"\b(asm|global_asm|llvm_asm)!": "inline assembly", r"\bModule::from_": "loads GPU code at run time"}
BAN = {"cpp_cuda": CXX, "cpp_kokkos": CXX, "julia_cuda": JL, "julia_ka": JL, "python_warp": PY, "python_triton": PY, "rust_cuda": RS, "rust_cubecl": RS}

# The judge checks CUDA libraries and Python sources for these itself. Our adapted tracks need the same rule at source level.
HOST = {r"\b(clock_gettime|gettimeofday|timespec_get|nanosleep|usleep|dlopen|dlsym|mmap|mprotect|ptrace|fork|popen|getenv|setenv|_?_?rdtscp?)\b": "uses a clock, sleep, process or loader"}
BAN["cpp_kokkos"] = {**CXX, **HOST, r"\b(chrono|filesystem|[io]?fstream|pthread_\w+|Kokkos::Timer)\b|\bstd::j?thread\b|(?<![\w.>])(sleep|sleep_for|system|clock|time|open|fopen)\s*\(": "uses a clock, sleep, file, thread or process",
    r'#\s*include\s*[<"](/|\.\.)': "includes an outside file", r"__global__|\bcuda[A-Z]\w*|\bCUDA_LAMBDA\b|\bcub::|\bthrust::": "uses CUDA directly instead of Kokkos"}
BAN["julia_cuda"] = BAN["julia_ka"] = {**JL, **HOST, r"\b(ccall|Libdl|Libc|Dates|Mmap|PythonCall|juliacall|pyimport|time_ns|systemsleep|Timer|Threads|Distributed|ENV|getfield|getproperty|invokelatest)\b|@(ccall|async|spawn|elapsed|time\w*)\b": "uses a clock, sleep, file, thread, process or foreign call"}
JL_CALLS = ("time", "sleep", "open", "run", "read", "readlines", "readline", "write", "pipeline", "eval", "include")   # allowed only as the solution's own functions
BAN["julia_ka"] = {**BAN["julia_ka"], r"@cuda\b|\bCUDA\.@|\b(threadIdx|blockIdx|blockDim|gridDim|sync_threads|sync_warp)\b": "uses CUDA.jl kernels directly instead of KernelAbstractions"}
for _t in ("rust_cuda", "rust_cubecl"):
    BAN[_t] = {**RS, **HOST, r"\bstd::(time|fs|process|net|thread|env|os|arch)\b|\b(core|std)::arch\b|\buse\s+(std|core)::\{|\b(Instant|SystemTime|libloading|cudarc|cust_raw|driver_sys)\b|\b(include|include_str|include_bytes|env|option_env)!": "uses a clock, file, thread, process, raw driver call or outside file (write `use std::x;` one per line)",
        r'\bextern\s*"C"\s*\{': "declares foreign functions", r"\badopted\b|\bcuda_builder\b|\b__private\b": "touches the judge's adapter"}
NEED = {"python_warp": (r"@(\w+\.)?kernel\b", "a Warp @kernel"), "julia_ka": (r"@kernel\b", "a KernelAbstractions @kernel"), "julia_cuda": (r"@cuda\b", "a kernel launched with @cuda"),
        "rust_cuda": (r"#\[kernel", "a rust-cuda #[kernel]"), "rust_cubecl": (r"#\[cube", "a #[cube] kernel"), "cpp_kokkos": (r"\bparallel_(for|reduce|scan)\b", "a Kokkos parallel pattern")}

def check(track, text):
    t = re.sub(r"#=.*?=#|#(?!\[|!\[|include|define|if|el|end|pragma)[^\n]*", " ", text, flags=re.S) if track[:2] in ("ju", "py") else re.sub(r"/\*.*?\*/|//[^\n]*", " ", text, flags=re.S)
    bad = [why for pat, why in {**ANY, **BAN[track]}.items() if re.search(pat, t)]
    if track[:5] == "julia": bad += [f"calls {n}()" for n in JL_CALLS if re.search(rf"(?<![\w.!@]){n}\(", t) and not re.search(rf"\bfunction {n}\(|^\s*{n}\([^\n]*\)\s*=", t, re.M) or re.search(rf"\bBase\.{n}\b", t)]
    return bad + ([f"must contain {NEED[track][1]}"] if track in NEED and not re.search(NEED[track][0], t) else [])

def self_test():
    bad = [("cpp_cuda", 'asm volatile("add.s32 %0, %1, %2;" : "=r"(a));'), ("cpp_cuda", "__asm__(\"nop\");"), ("cpp_cuda", "nvrtcCompileProgram(p, 0, 0);"),
           ("julia_cuda", 'Base.llvmcall("ret void", Cvoid, Tuple{})'), ("julia_ka", '@asmcall("nop")'), ("python_warp", "@wp.func_native(snippet)"),
           ("python_triton", "torch.cuda._compile_kernel; cupy.RawKernel(src, 'k')"), ("rust_cuda", 'asm!("nop");'), ("rust_cuda", 'Module::from_ptx(P, &[])'), ("cpp_kokkos", "parallel_for(n, f); std::this_thread::sleep_for(x);"),
           ("julia_cuda", "@cuda f(a); t = time_ns()"), ("julia_cuda", "using PythonCall; @cuda f(a)"), ("julia_ka", "@kernel f() = 0; CUDA.@sync g()"), ("rust_cuda", "#[kernel] unsafe fn f() {} use std::time::Instant;"),
           ("rust_cubecl", '#[cube] fn f() {} const S: &str = include_str!("/x");'), ("python_warp", "import torch"), ("rust_cubecl", "fn f() {}"),
           ("rust_cuda", '#[kernel] unsafe fn f() {} extern "C" { fn clock() -> i64; }'), ("rust_cuda", "#[kernel] unsafe fn f() {} use std::{time, fs};"), ("cpp_kokkos", "parallel_for(n, f); auto t = std::clock();"),
           ("julia_cuda", "@cuda f(a); readlines(p)"), ("julia_cuda", "@cuda f(a); CUBLAS.gemm!(a)"), ("python_triton", "torch.matmul(a, b)"), ("cpp_cuda", "cublasDgemm(h);")]
    ok = [("cpp_cuda", "// asm is not used\nint a = __viaddmax_s32(x, y, z);"), ("cpp_cuda", "/* no PTX, no asm */ __global__ void f() {}"), ("julia_cuda", "# llvmcall avoided\n@cuda f(a)"),
          ("python_triton", "# no RawKernel\n@triton.jit\ndef f(a): pass"), ("rust_cubecl", "// asm!\n#[cube] fn f() {}"),
          ("cpp_cuda", "int asm_count = 0; auto system = 1;"), ("cpp_kokkos", 'auto system = 1; parallel_for(n, f); Kokkos::fence("asm");'), ("julia_cuda", "function run(a)\n @cuda f(a)\nend\nrun(x)"), ("julia_ka", "@kernel f() = 0; t = CUDA.zeros(4)")]
    fail = [x for x in bad if not check(*x)] + [x for x in ok if check(*x)]
    print("self-test", "FAILED " + repr(fail) if fail else f"ok ({len(bad)} rejected, {len(ok)} accepted)"); return bool(fail)

if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]: sys.exit(self_test())
    why = check(sys.argv[1], open(sys.argv[2]).read()); print("\n".join(why) or "clean"); sys.exit(bool(why))
