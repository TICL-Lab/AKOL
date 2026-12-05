# Child process for CUDA.jl kernels (all Julia kernels of one task in ONE
# process, so CUDA.jl loads once). Same protocol as child_py.py: inputs on the
# device once; per kernel: correctness calls on every case (outputs saved for
# the parent's check), then interleaved timing against the starter; progress
# lines "start"/"done"/"error"/"fatal" let the parent resume after a crash.
# Each kernel file is included into its own anonymous module, so every file
# can define `deposit!` / `sptrsv!` and helpers without clashes.
#
#   LANGPROBE_JL_CPU=1  -> no CUDA: plain Arrays (local test of this script
#                          with the plain-Julia stand-ins in dry/)
#   --load-only --func NAME --kernels LIST  -> include every file, check the
#                          function exists (no GPU, no inputs needed)

const CPU = get(ENV, "LANGPROBE_JL_CPU", "0") == "1"
if !CPU
    using CUDA
end

function parse_args(v)
    d = Dict{String,String}()
    i = 1
    while i <= length(v)
        if v[i] == "--load-only"
            d["load-only"] = "1"; i += 1
        else
            d[v[i][3:end]] = v[i+1]; i += 2
        end
    end
    return d
end
const A = parse_args(ARGS)

if CPU
    sync() = nothing
    todev(a) = a
    elapsed_ms(g) = (g(); nothing)
    context_alive() = true
else
    @eval begin
        sync() = CUDA.synchronize()
        todev(a) = CuArray(a)
        elapsed_ms(g) = 1e3 * CUDA.@elapsed g()
        function context_alive()
            try
                y = CUDA.ones(Float64, 4)
                CUDA.synchronize()
                return sum(Array(y)) == 4.0
            catch
                return false
            end
        end
    end
end

const DT = Dict("int32" => Int32, "int64" => Int64, "float64" => Float64)

const MODULES = Module[]   # keep every kernel module rooted (anonymous modules are not)

function load_kernel(path, tag, func)
    m = Module(Symbol("K_", replace(tag, r"[^A-Za-z0-9_]" => "_")))
    push!(MODULES, m)
    Base.include(m, abspath(path))
    f = Base.invokelatest(getfield, m, Symbol(func))
    return f
end

oneline(s) = replace(replace(s, '\n' => " | "), '\t' => " ")
errmsg(e, bt) = oneline(first(sprint(showerror, e, bt), 1500))

function kernel_list(path)
    out = Tuple{String,String}[]
    for line in eachline(path)
        isempty(strip(line)) && continue
        kid, p = split(line, '\t')
        push!(out, (String(kid), String(p)))
    end
    return out
end

# ---------------------------------------------------------------- load-only
function load_only()
    ok = true
    for (kid, path) in kernel_list(A["kernels"])
        t0 = time()
        try
            f = load_kernel(path, kid, A["func"])
            println("include $kid OK ($(round(time() - t0, digits=1)) s) ", typeof(f))
        catch e
            ok = false
            println("include $kid FAIL: ", errmsg(e, catch_backtrace()))
        end
    end
    return ok
end
haskey(A, "load-only") && exit(load_only() ? 0 : 1)

# ---------------------------------------------------------------- manifest
mutable struct Case
    name::String
    timed::Bool
    repeat::Bool
    scalars::Dict{String,Int}
    inputs::Vector{Tuple{String,DataType,Int}}
    outputs::Vector{Tuple{String,DataType,Int}}
end

func = ""
argspec = Tuple{String,String}[]
cases = Case[]
for line in eachline(joinpath(A["work"], "manifest.txt"))
    w = split(line)
    if w[1] == "func"
        global func = String(w[2])
    elseif w[1] == "args"
        for a in w[2:end]
            k, n = split(a, ':')
            push!(argspec, (String(k), String(n)))
        end
    elseif w[1] == "case"
        push!(cases, Case(String(w[2]), w[3] == "1", w[4] == "1", Dict{String,Int}(), [], []))
    elseif w[1] == "scalar"
        cases[end].scalars[String(w[2])] = parse(Int, w[3])
    elseif w[1] == "input"
        push!(cases[end].inputs, (String(w[2]), DT[w[3]], parse(Int, w[4])))
    elseif w[1] == "output"
        push!(cases[end].outputs, (String(w[2]), DT[w[3]], parse(Int, w[4])))
    end
end

function progress(kind, kid, msg="")
    open(A["progress"], "a") do io
        print(io, kind, '\t', kid, isempty(msg) ? "" : "\t" * msg, '\n')
        flush(io)
    end
end

function mem_avail()
    try
        for line in eachline("/proc/meminfo")
            startswith(line, "MemAvailable") && return "host MemAvailable $(parse(Int, split(line)[2]) ÷ 1024) MiB"
        end
    catch
    end
    return "host free $(Sys.free_memory() ÷ 2^20) MiB"
end
println("[child julia] start (CUDA.jl loaded); $(mem_avail())"); flush(stdout)

tl0 = time()
loaded = []
for c in cases
    ins = Dict{String,Any}()
    for (name, T, n) in c.inputs
        a = Vector{T}(undef, n)
        read!(joinpath(A["work"], "cases", c.name, name * ".bin"), a)
        ins[name] = todev(a)
    end
    outs = Dict{String,Any}(name => todev(Vector{T}(undef, n)) for (name, T, n) in c.outputs)
    push!(loaded, (c, ins, outs))
    CPU || GC.gc(false)          # drop the host copies of this case before reading the next
end
sync()
CPU || GC.gc()
println("[child julia] $(length(cases)) cases loaded in $(round(time() - tl0, digits=1)) s (CPU mode: $CPU); $(mem_avail())")
flush(stdout)

callargs(c, ins, outs) = [k == "scalar" ? c.scalars[n] : (k == "in" ? ins[n] : outs[n]) for (k, n) in argspec]
callk(f, c, ins, outs) = (Base.invokelatest(f, callargs(c, ins, outs)...); nothing)

function poison(outs)
    for o in values(outs)
        eltype(o) == Float64 ? fill!(o, NaN) : fill!(o, -1)
    end
end

function save(outs, kdir, cname, tag)
    for (name, o) in outs
        write(joinpath(kdir, "$cname.$tag.$name.bin"), Array(o))
    end
end

function timed_call(f, c, ins, outs)
    poison(outs); sync()
    t0 = time_ns()
    ev = elapsed_ms(() -> callk(f, c, ins, outs))
    sync()
    return (time_ns() - t0) / 1e6, ev
end

jsonarr(v) = "[" * join(string.(v), ", ") * "]"

base = try
    b = load_kernel(A["base"], "base", func)
    for (c, ins, outs) in loaded   # untimed: compile the starter (JIT) before any timing
        c.timed && callk(b, c, ins, outs)
    end
    sync()
    b
catch e
    progress("fatal", "base", errmsg(e, catch_backtrace()))
    exit(4)
end

warm = parse(Int, get(A, "warm", "3"))
reps = parse(Int, get(A, "reps", "10"))
timing_path = joinpath(A["out"], "timing.jsonl")

for (kid, path) in kernel_list(A["kernels"])
    progress("start", kid)
    kdir = joinpath(A["out"], split(kid, '/'; limit=2)[2])
    mkpath(kdir)
    tk = time()
    try
        f = load_kernel(path, kid, func)
        for (c, ins, outs) in loaded
            poison(outs); sync()
            callk(f, c, ins, outs); sync()          # the first call also pays the JIT
            save(outs, kdir, c.name, "check")
            if c.repeat
                poison(outs); sync()
                callk(f, c, ins, outs); sync()
                save(outs, kdir, c.name, "repeat")
            end
        end
        tcheck = time() - tk
        for (c, ins, outs) in loaded
            c.timed || continue
            for _ in 1:warm
                timed_call(f, c, ins, outs)
                timed_call(base, c, ins, outs)
            end
            cw, bw, ce, be = Float64[], Float64[], Float64[], Float64[]
            for r in 0:reps-1
                order = iseven(r) ? (:c, :b) : (:b, :c)
                for who in order
                    w, e = timed_call(who == :c ? f : base, c, ins, outs)
                    push!(who == :c ? cw : bw, w)
                    e === nothing || push!(who == :c ? ce : be, e)
                    if who == :c && r == reps - 1
                        save(outs, kdir, c.name, "timed")   # output of the last timed repetition
                    end
                end
            end
            open(timing_path, "a") do io
                println(io, "{\"kernel\": \"$kid\", \"case\": \"$(c.name)\", \"cand_wall_ms\": $(jsonarr(cw)), ",
                        "\"base_wall_ms\": $(jsonarr(bw)), \"cand_event_ms\": $(jsonarr(ce)), \"base_event_ms\": $(jsonarr(be))}")
            end
        end
        println("[child julia] $kid: checks $(round(tcheck, digits=1)) s, total $(round(time() - tk, digits=1)) s")
        flush(stdout)
        progress("done", kid)
    catch e
        msg = errmsg(e, catch_backtrace())
        println("[child julia] $kid: ERROR $msg"); flush(stdout)
        progress("error", kid, msg)
        progress("done", kid)
        if !context_alive()
            println("[child julia] CUDA context unusable after $kid; exiting for a restart"); flush(stdout)
            exit(3)
        end
    end
end
println("[child julia] all kernels done")
