# Cloud-in-cell deposition with warp-level aggregation.
# Lanes of a warp whose particles share a base cell (found with match_any_sync)
# add their eight corner contributions together with a log-step tree reduction
# in registers. Only the lowest lane of each group then issues the eight Float64
# atomic adds. This only reorders the additions, which the task allows.
using CUDA

const FULLMASK = 0xffffffff

function zero_mesh_kernel2!(rho, n::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    while i <= n
        @inbounds rho[i] = 0.0
        i += stride
    end
    return nothing
end

function deposit_kernel2!(cell, fx, fy, fz, q, rho, npart::Int32, nx::Int32, ny::Int32, nz::Int32)
    tid = threadIdx().x - Int32(1)
    lane = tid & Int32(31)
    p = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    valid = p <= npart

    c = Int32(-1)
    v0 = 0.0; v1 = 0.0; v2 = 0.0; v3 = 0.0
    v4 = 0.0; v5 = 0.0; v6 = 0.0; v7 = 0.0
    if valid
        @inbounds begin
            c = cell[p]
            wx1 = fx[p]; wy1 = fy[p]; wz1 = fz[p]
            qp = q[p]
        end
        wx0 = 1.0 - wx1; wy0 = 1.0 - wy1; wz0 = 1.0 - wz1
        qz0 = qp * wz0; qz1 = qp * wz1
        a00 = qz0 * wy0; a10 = qz0 * wy1
        a01 = qz1 * wy0; a11 = qz1 * wy1
        v0 = a00 * wx0; v1 = a00 * wx1
        v2 = a10 * wx0; v3 = a10 * wx1
        v4 = a01 * wx0; v5 = a01 * wx1
        v6 = a11 * wx0; v7 = a11 * wx1
    end

    peers = CUDA.match_any_sync(FULLMASK, c)
    first = trailing_zeros(peers)            # 0-based lane of group leader
    rel = Int32(count_ones(peers << (Int32(32) - lane)))
    rest = peers & (0xfffffffe << lane)
    # Determine shfl lane indexing convention robustly (1-based vs 0-based).
    off = CUDA.shfl_sync(FULLMASK, lane, Int32(1))

    while CUDA.vote_any_sync(FULLMASK, rest != UInt32(0))
        nxt = rest == UInt32(0) ? Int32(0) : Int32(trailing_zeros(rest)) + Int32(1)
        src = max(nxt, Int32(1)) - off
        t0 = CUDA.shfl_sync(FULLMASK, v0, src)
        t1 = CUDA.shfl_sync(FULLMASK, v1, src)
        t2 = CUDA.shfl_sync(FULLMASK, v2, src)
        t3 = CUDA.shfl_sync(FULLMASK, v3, src)
        t4 = CUDA.shfl_sync(FULLMASK, v4, src)
        t5 = CUDA.shfl_sync(FULLMASK, v5, src)
        t6 = CUDA.shfl_sync(FULLMASK, v6, src)
        t7 = CUDA.shfl_sync(FULLMASK, v7, src)
        if nxt != Int32(0)
            v0 += t0; v1 += t1; v2 += t2; v3 += t3
            v4 += t4; v5 += t5; v6 += t6; v7 += t7
        end
        done = (rel & Int32(1)) != Int32(0)
        rest &= ~CUDA.vote_ballot_sync(FULLMASK, done)
        rel >>= Int32(1)
    end

    if valid && lane == first
        @inbounds begin
            ix = c % nx; r = c ÷ nx
            iy = r % ny; iz = r ÷ ny
            jx = ix + Int32(1); jx = jx == nx ? Int32(0) : jx
            jy = iy + Int32(1); jy = jy == ny ? Int32(0) : jy
            jz = iz + Int32(1); jz = jz == nz ? Int32(0) : jz
            o = Int32(1)
            r00 = nx * (iy + ny * iz) + o
            r10 = nx * (jy + ny * iz) + o
            r01 = nx * (iy + ny * jz) + o
            r11 = nx * (jy + ny * jz) + o
            CUDA.@atomic rho[ix + r00] += v0
            CUDA.@atomic rho[jx + r00] += v1
            CUDA.@atomic rho[ix + r10] += v2
            CUDA.@atomic rho[jx + r10] += v3
            CUDA.@atomic rho[ix + r01] += v4
            CUDA.@atomic rho[jx + r01] += v5
            CUDA.@atomic rho[ix + r11] += v6
            CUDA.@atomic rho[jx + r11] += v7
        end
    end
    return nothing
end

function deposit!(cell, fx, fy, fz, q, rho, npart, nx, ny, nz)
    threads = 256
    ncell = nx * ny * nz
    zblocks = min(cld(ncell, threads), 40 * 32)
    @cuda threads=threads blocks=zblocks zero_mesh_kernel2!(rho, Int32(ncell))
    if npart > 0
        @cuda threads=threads blocks=cld(npart, threads) deposit_kernel2!(cell, fx, fy, fz, q, rho,
            Int32(npart), Int32(nx), Int32(ny), Int32(nz))
    end
    return nothing
end
