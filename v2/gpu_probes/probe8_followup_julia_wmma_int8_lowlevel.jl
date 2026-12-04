# Follow-up to p5: high-level WMMA rejects Int8. Do CUDA.jl's low-level llvm_wmma_* s8 intrinsics work?
using CUDA
s8names = sort(String.(filter(x -> occursin(r"m16n16k16.*_(s8|s32)$", String(x)), names(WMMA; all=true))))
println("low-level m16n16k16 s8/s32 wrappers (", length(s8names), "): ", join(filter(n -> occursin("col", n) && !occursin("row", n), s8names), ", "))

const LA = getfield(WMMA, :llvm_wmma_load_a_col_m16n16k16_global_stride_s8)
const LB = getfield(WMMA, :llvm_wmma_load_b_col_m16n16k16_global_stride_s8)
const LC = getfield(WMMA, :llvm_wmma_load_c_col_m16n16k16_global_stride_s32)
const MMA = getfield(WMMA, :llvm_wmma_mma_col_col_m16n16k16_s8)
const SD = getfield(WMMA, :llvm_wmma_store_d_col_m16n16k16_global_stride_s32)

function k(a, b, c, d)
    af = LA(pointer(a), Int32(16))
    bf = LB(pointer(b), Int32(16))
    cf = LC(pointer(c), Int32(16))
    df = MMA(af, bf, cf)
    SD(pointer(d), df, Int32(16))
    return nothing
end

A = CuArray(rand(Int8(-128):Int8(127), 16, 16)); B = CuArray(rand(Int8(-128):Int8(127), 16, 16))
C = CUDA.zeros(Int32, 16, 16); D = CUDA.zeros(Int32, 16, 16)
try
    io = IOBuffer()
    CUDA.@device_code_ptx io=io @cuda threads=32 k(A, B, C, D)
    CUDA.synchronize()
    ref = Int32.(Array(A)) * Int32.(Array(B))
    ptx = String(take!(io))
    mma = unique([strip(l) for l in split(ptx, '\n') if occursin("wmma.mma", l)])
    println("low-level INT8 WMMA: ran; exact match: ", Array(D) == ref, "; PTX: ", mma)
catch e
    println("low-level INT8 WMMA FAILED -> ", first(sprint(showerror, e), 600))
end
