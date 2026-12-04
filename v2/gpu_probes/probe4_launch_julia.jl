# Fact 4 (CUDA.jl): per-launch cost of an empty / trivial kernel, median over many launches.
using CUDA, Statistics

function empty_k()
    return nothing
end
function trivial_k(x)
    i = threadIdx().x
    @inbounds x[i] += 1f0
    return nothing
end

x = CUDA.zeros(Float32, 1024)

function bench(name, launch; n=20000)
    for _ in 1:1000; launch(); end
    CUDA.synchronize()
    a = Float64[]
    for i in 1:n
        t0 = time_ns(); launch(); push!(a, (time_ns() - t0) / 1e3)
        i % 1000 == 0 && CUDA.synchronize()
    end
    CUDA.synchronize()
    s = Float64[]
    for _ in 1:n
        t0 = time_ns(); launch(); CUDA.synchronize(); push!(s, (time_ns() - t0) / 1e3)
    end
    t0 = time_ns()
    for _ in 1:10000; launch(); end
    CUDA.synchronize()
    loop = (time_ns() - t0) / 1e3 / 10000
    println("CUDA.jl $(rpad(name, 8)) median async(launch only) $(round(median(a), digits=2)) us | median launch+sync $(round(median(s), digits=2)) us | loop throughput $(round(loop, digits=2)) us/launch")
end

# precompiled kernel objects (the cheap path) and the @cuda macro path (includes cache lookup)
ke = @cuda launch=false empty_k()
kt = @cuda launch=false trivial_k(x)
bench("empty", () -> ke(; threads=1))
bench("trivial", () -> kt(x; threads=256))
bench("empty@cuda", () -> @cuda threads=1 empty_k())
bench("triv@cuda", () -> @cuda threads=256 trivial_k(x))
