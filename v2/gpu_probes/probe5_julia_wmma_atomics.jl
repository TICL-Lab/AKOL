# Fact 5: CUDA.jl INT8 WMMA availability, and Float64 atomics (CUDA.@atomic) under contention.
using CUDA
println("device: ", name(device()), "  capability: ", capability(device()))

const HAVE_PTX = isdefined(CUDA, Symbol("@device_code_ptx"))
println("CUDA.jl has @device_code_ptx: ", HAVE_PTX)
function run_k(ex)  # launch the kernel expression; return its PTX if the reflection macro exists
    if HAVE_PTX
        io = IOBuffer(); Core.eval(Main, :(CUDA.@device_code_ptx io=$io $ex)); return String(take!(io))
    else
        Core.eval(Main, ex); return ""
    end
end
ptxlines(s, pat) = sort(unique([split(strip(l))[1] for l in split(s, '\n') if occursin(pat, l) && !isempty(strip(l))]))

# ---- Float64 atomics ----
function atom!(a, n)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= n
        CUDA.@atomic a[mod1(i, 4)] += 1.0 + 2.0^-30
    end
    return nothing
end
n = 1 << 22
a = CUDA.zeros(Float64, 4)
s = run_k(:(@cuda threads=256 blocks=$(cld(n, 256)) atom!($a, $n)))
CUDA.synchronize()
exact = (n ÷ 4) * (1.0 + 2.0^-30)
println("Float64 @atomic: expected $(exact) got $(Array(a)) exact: $(all(Array(a) .== exact))")
println("Float64 @atomic PTX: ", ptxlines(s, "atom"), " ", ptxlines(s, "red."))

# ---- WMMA ----
function wmma_k(a, b, c, ::Type{T}) where {T}
    conf = WMMA.Config{16, 16, 16, T}
    af = WMMA.load_a(pointer(a), 16, WMMA.ColMajor, conf)
    bf = WMMA.load_b(pointer(b), 16, WMMA.ColMajor, conf)
    cf = WMMA.fill_c(zero(T), conf)
    df = WMMA.mma(af, bf, cf, conf)
    WMMA.store_d(pointer(c), df, 16, WMMA.ColMajor, conf)
    return nothing
end

println("WMMA intrinsics mentioning s8/u8: ",
        length(filter(x -> occursin(r"_(s8|u8)", String(x)), names(WMMA; all=true))))

for (label, Tin, Tacc) in (("Float16->Float32", Float16, Float32), ("Int8->Int32", Int8, Int32))
    try
        A = Tin <: Integer ? CuArray(rand(Tin(-128):typemax(Tin), 16, 16)) : CuArray(rand(Tin, 16, 16))
        B = Tin <: Integer ? CuArray(rand(Tin(-128):typemax(Tin), 16, 16)) : CuArray(rand(Tin, 16, 16))
        C = CUDA.zeros(Tacc, 16, 16)
        s = run_k(:(@cuda threads=32 wmma_k($A, $B, $C, $Tacc)))
        CUDA.synchronize()
        ref = Tacc.(Array(A)) * Tacc.(Array(B))
        ok = Tin <: Integer ? Array(C) == ref : isapprox(Array(C), ref; rtol=1e-2)
        println("WMMA $label: compiled and ran; matches reference: $ok; PTX: ", ptxlines(s, "wmma.mma"))
    catch e
        println("WMMA $label: FAILED -> ", first(sprint(showerror, e), 400))
    end
end
