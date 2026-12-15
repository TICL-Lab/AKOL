using CUDA

# Split the points into CHUNKS pieces; each thread handles one piece, then the pieces are combined.
function chunk_range(radius, ends, size, N, nc)
    c = Int64((blockIdx().x - 1) * blockDim().x + threadIdx().x - 1)
    (c >= nc) && return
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
    return
end

function full_range(ends, limits, CHUNKS)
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
    return
end

function chunk_histogram(data, radius, limits, sums, counts, size, N, npt, nc)
    c = Int64((blockIdx().x - 1) * blockDim().x + threadIdx().x - 1)
    (c >= nc) && return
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
    return
end

function combine(sums, counts, out, CHUNKS, npt, nb)
    b = Int64((blockIdx().x - 1) * blockDim().x + threadIdx().x - 1)
    (b >= nb) && return
    @inbounds begin
        s = 0.0
        n = 0.0
        for c in 0:CHUNKS-1
            s = s + sums[c * npt + b + 1]
            n = n + counts[c * npt + b + 1]
        end
        out[b + 1] = s / n
    end
    return
end

function azimint_hist_fp64!(data::CuVector{Float64}, out::CuVector{Float64}, radius::CuVector{Float64}, N::Int64, npt::Int64)
    CHUNKS = 4096
    size = (N + CHUNKS - 1) ÷ CHUNKS
    ends = CuArray{Float64}(undef, 2 * CHUNKS)
    limits = CuArray{Float64}(undef, 2)
    sums = CuArray{Float64}(undef, CHUNKS * npt)
    counts = CuArray{Float64}(undef, CHUNKS * npt)
    @cuda threads=256 blocks=cld(CHUNKS, 256) chunk_range(radius, ends, size, N, CHUNKS)
    @cuda threads=1 blocks=1 full_range(ends, limits, CHUNKS)
    @cuda threads=256 blocks=cld(CHUNKS, 256) chunk_histogram(data, radius, limits, sums, counts, size, N, npt, CHUNKS)
    @cuda threads=256 blocks=cld(npt, 256) combine(sums, counts, out, CHUNKS, npt, npt)
    CUDA.unsafe_free!(ends)
    CUDA.unsafe_free!(limits)
    CUDA.unsafe_free!(sums)
    CUDA.unsafe_free!(counts)
    return
end
