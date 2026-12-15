using CUDA, KernelAbstractions

# Split the points into CHUNKS pieces; each thread handles one piece, then the pieces are combined.
@kernel function chunk_range(@Const(radius), ends, size, N)
    c = @index(Global, Linear) - 1
    @inbounds begin
        lo = radius[1]
        hi = radius[1]
        first = c * size
        last = ifelse(first + size < N, first + size, N)
        for p in first:last-1
            r = radius[p + 1]
            lo = ifelse(r < lo, r, lo)
            hi = ifelse(r > hi, r, hi)
        end
        ends[2 * c + 1] = lo
        ends[2 * c + 2] = hi
    end
end

@kernel function full_range(@Const(ends), limits, CHUNKS)
    @inbounds begin
        lo = ends[1]
        hi = ends[2]
        for c in 1:CHUNKS-1
            a = ends[2 * c + 1]
            b = ends[2 * c + 2]
            lo = ifelse(a < lo, a, lo)
            hi = ifelse(b > hi, b, hi)
        end
        limits[1] = lo
        limits[2] = hi
    end
end

@kernel function chunk_histogram(@Const(data), @Const(radius), @Const(limits), sums, counts, size, N, npt)
    c = @index(Global, Linear) - 1
    @inbounds begin
        lo = limits[1]
        width = (limits[2] - lo) / Float64(npt)
        for b in 0:npt-1
            sums[c * npt + b + 1] = 0.0
            counts[c * npt + b + 1] = 0.0
        end
        first = c * size
        last = ifelse(first + size < N, first + size, N)
        for p in first:last-1
            r = radius[p + 1]
            guess = unsafe_trunc(Int64, (r - lo) / width)
            slot = ifelse(guess < npt - 1, guess, npt - 1)
            if r < lo + Float64(slot) * width
                slot = slot - 1
            end
            if slot < npt - 1
                if r >= lo + Float64(slot + 1) * width
                    slot = slot + 1
                end
            end
            q = c * npt + slot
            sums[q + 1] = sums[q + 1] + data[p + 1]
            counts[q + 1] = counts[q + 1] + 1.0
        end
    end
end

@kernel function combine(@Const(sums), @Const(counts), out, CHUNKS, npt)
    b = @index(Global, Linear) - 1
    @inbounds begin
        s = 0.0
        n = 0.0
        for c in 0:CHUNKS-1
            s = s + sums[c * npt + b + 1]
            n = n + counts[c * npt + b + 1]
        end
        out[b + 1] = s / n
    end
end

function azimint_hist_fp64!(data::CuVector{Float64}, out::CuVector{Float64}, radius::CuVector{Float64}, N::Int64, npt::Int64)
    backend = CUDABackend()
    CHUNKS = 4096
    size = (N + CHUNKS - 1) ÷ CHUNKS
    ends = KernelAbstractions.allocate(backend, Float64, 2 * CHUNKS)
    limits = KernelAbstractions.allocate(backend, Float64, 2)
    sums = KernelAbstractions.allocate(backend, Float64, CHUNKS * npt)
    counts = KernelAbstractions.allocate(backend, Float64, CHUNKS * npt)
    chunk_range(backend, 256)(radius, ends, size, N; ndrange=CHUNKS)
    full_range(backend, 256)(ends, limits, CHUNKS; ndrange=1)
    chunk_histogram(backend, 256)(data, radius, limits, sums, counts, size, N, npt; ndrange=CHUNKS)
    combine(backend, 256)(sums, counts, out, CHUNKS, npt; ndrange=npt)
    KernelAbstractions.unsafe_free!(ends)
    KernelAbstractions.unsafe_free!(limits)
    KernelAbstractions.unsafe_free!(sums)
    KernelAbstractions.unsafe_free!(counts)
    return
end
