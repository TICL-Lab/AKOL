# Fact 6 (CUDA.jl): kernels to run under compute-sanitizer. Arg "clean", "oob" or "race".
using CUDA
mode = isempty(ARGS) ? "clean" : ARGS[1]

function k!(out, off, sync)
    s = CuStaticSharedArray(Int32, 256)
    t = threadIdx().x
    @inbounds s[t] = t
    sync && sync_threads()
    @inbounds v = s[mod1(t + 1, 256)]
    @inbounds out[t + off] = v
    return nothing
end
out = CUDA.zeros(Int32, 256)
off = mode == "oob" ? (1 << 24) : 0
@cuda threads=256 k!(out, off, mode != "race")
CUDA.synchronize()
println("julia ", mode, " done")
