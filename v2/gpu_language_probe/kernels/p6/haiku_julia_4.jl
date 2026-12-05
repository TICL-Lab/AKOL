# CIC deposition without atomics on the mesh: counting-sort particles by base
# cell (only integer atomics), then one thread per mesh cell gathers the
# contributions of the 8 neighbouring base cells. Every mesh cell is written
# exactly once, so no zeroing pass is needed.
using CUDA

const HRAW = Ref{Any}(nothing)   # histogram / offsets (raw)
const HSCN = Ref{Any}(nothing)   # inclusive scan, later used as cursor/offsets
const SDAT = Ref{Any}(nothing)   # sorted particle data: [fx, fy, fz, q] per slot

function getbuf(r::Ref{Any}, T, n::Int)
    b = r[]
    if b === nothing || length(b) != n
        b = CuArray{T}(undef, n)
        r[] = b
    end
    return b
end

# H[c+1] += 1 for every particle in base cell c
function hist_kernel!(cell, H, npart::Int)
    p = Int((blockIdx().x - 1) * blockDim().x + threadIdx().x)
    if p <= npart
        @inbounds begin
            c = Int(cell[p])
            CUDA.@atomic H[c + 1] += Int32(1)
        end
    end
    return nothing
end

# After the inclusive scan S[c+1] = end(c). Each particle takes slot old-1
# (0-based) by decrementing; afterwards S[c+1] = start(c).
function scatter_kernel!(cell, fx, fy, fz, q, S, SD, npart::Int)
    p = Int((blockIdx().x - 1) * blockDim().x + threadIdx().x)
    if p <= npart
        @inbounds begin
            c = Int(cell[p])
            old = CUDA.atomic_add!(pointer(S, c + 1), Int32(-1))
            idx = 4 * (Int(old) - 1)
            SD[idx + 1] = fx[p]
            SD[idx + 2] = fy[p]
            SD[idx + 3] = fz[p]
            SD[idx + 4] = q[p]
        end
    end
    return nothing
end

@inline function accum_range(acc, SD, s::Int, e::Int, dx::Int, dy::Int, dz::Int)
    for p in (s + 1):e
        i = 4 * (p - 1)
        @inbounds begin
            fxp = SD[i + 1]
            fyp = SD[i + 2]
            fzp = SD[i + 3]
            qp = SD[i + 4]
        end
        wx = dx == 0 ? 1.0 - fxp : fxp
        wy = dy == 0 ? 1.0 - fyp : fyp
        wz = dz == 0 ? 1.0 - fzp : fzp
        acc += qp * wx * wy * wz
    end
    return acc
end

function gather_kernel!(S, SD, rho, nx::Int, ny::Int, nz::Int, ncell::Int)
    c1 = Int((blockIdx().x - 1) * blockDim().x + threadIdx().x)
    if c1 <= ncell
        c = c1 - 1
        ix = c % nx
        r = c ÷ nx
        iy = r % ny
        iz = r ÷ ny
        acc = 0.0
        for dz in 0:1
            bz = iz - dz
            if bz < 0
                bz += nz
            end
            for dy in 0:1
                by = iy - dy
                if by < 0
                    by += ny
                end
                for dx in 0:1
                    bx = ix - dx
                    if bx < 0
                        bx += nx
                    end
                    b = bx + nx * (by + ny * bz)
                    @inbounds s = Int(S[b + 1])
                    @inbounds e = Int(S[b + 2])
                    acc = accum_range(acc, SD, s, e, dx, dy, dz)
                end
            end
        end
        @inbounds rho[c1] = acc
    end
    return nothing
end

function deposit!(cell, fx, fy, fz, q, rho, npart, nx, ny, nz)
    threads = 256
    ncell = nx * ny * nz
    H = getbuf(HRAW, Int32, ncell + 1)
    S = getbuf(HSCN, Int32, ncell + 1)
    SD = getbuf(SDAT, Float64, 4 * npart)
    fill!(H, Int32(0))
    @cuda threads=threads blocks=cld(npart, threads) hist_kernel!(cell, H, npart)
    accumulate!(+, S, H)
    @cuda threads=threads blocks=cld(npart, threads) scatter_kernel!(cell, fx, fy, fz, q, S, SD, npart)
    @cuda threads=threads blocks=cld(ncell, threads) gather_kernel!(S, SD, rho, nx, ny, nz, ncell)
    return nothing
end
