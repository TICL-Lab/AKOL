#!/usr/bin/env python3
"""AKOL's own gate, on top of HPCAgent-Bench's: reject inline assembly and code loaded or compiled at run time.

  check_source.py <track> <file>     exit 0 if clean, 1 with the reasons otherwise
  check_source.py --self-test

A text check after removing comments. It catches plain use, not deliberate hiding, so flagged and top results still need reading."""
import re, sys
ANY = {r"\.(ptx|cubin|fatbin)\b": "loads a compiled GPU binary", r"\bcuModuleLoad|\bcuLink(Create|Add)": "loads GPU code at run time",
       r"\bnvrtc": "compiles GPU code at run time", r"\.version\s+\d+\.\d+[\s\\n]+\.target": "contains PTX text"}
CXX = {r"\b(__asm__|__asm|asm)\b": "inline assembly"}
JL = {r"\bllvmcall\b": "inline LLVM IR", r"@asmcall\b": "inline assembly", r"\bCuModule\b": "loads GPU code at run time"}
PY = {r"\bfunc_native\b|\bnative_snippet\b|native_func": "embeds native code", r"\bRawKernel\b|\bcompile_with_cache\b|\bcreate_program\b": "compiles CUDA source at run time"}
RS = {r"\b(asm|global_asm|llvm_asm)!": "inline assembly", r"\bModule::from_": "loads GPU code at run time"}
BAN = {"cpp_cuda": CXX, "cpp_kokkos": CXX, "julia_cuda": JL, "julia_ka": JL, "python_warp": PY, "python_triton": PY, "rust_cuda": RS, "rust_cubecl": RS}

def check(track, text):
    t = re.sub(r"#=.*?=#|#(?!\[|!\[|include|define|if|el|end|pragma)[^\n]*", " ", text, flags=re.S) if track[:2] in ("ju", "py") else re.sub(r"/\*.*?\*/|//[^\n]*", " ", text, flags=re.S)
    return [why for pat, why in {**ANY, **BAN[track]}.items() if re.search(pat, t)]

def self_test():
    bad = [("cpp_cuda", 'asm volatile("add.s32 %0, %1, %2;" : "=r"(a));'), ("cpp_cuda", "__asm__(\"nop\");"), ("cpp_cuda", "nvrtcCompileProgram(p, 0, 0);"),
           ("julia_cuda", 'Base.llvmcall("ret void", Cvoid, Tuple{})'), ("julia_ka", '@asmcall("nop")'), ("python_warp", "@wp.func_native(snippet)"),
           ("python_triton", "torch.cuda._compile_kernel; cupy.RawKernel(src, 'k')"), ("rust_cuda", 'asm!("nop");'), ("rust_cuda", 'Module::from_ptx(P, &[])')]
    ok = [("cpp_cuda", "// asm is not used\nint a = __viaddmax_s32(x, y, z);"), ("cpp_cuda", "/* no PTX, no asm */ __global__ void f() {}"), ("julia_cuda", "# llvmcall avoided\n@cuda f(a)"),
          ("python_triton", "# no RawKernel\n@triton.jit\ndef f(a): pass"), ("rust_cubecl", "// asm!\n#[cube] fn f() {}")]
    fail = [x for x in bad if not check(*x)] + [x for x in ok if check(*x)]
    print("self-test", "FAILED " + repr(fail) if fail else f"ok ({len(bad)} rejected, {len(ok)} accepted)"); return bool(fail)

if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]: sys.exit(self_test())
    why = check(sys.argv[1], open(sys.argv[2]).read()); print("\n".join(why) or "clean"); sys.exit(bool(why))
