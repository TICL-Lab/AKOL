# Dry-run stand-in (plain Julia on the CPU): the serial forward substitution
# of the CPU track's starter, same interface as the CUDA.jl files.
function sptrsv!(row_ptr, col_idx, val, b, z, n, R, x, xs)
    m = (n + 3) ÷ 4
    @inbounds for k in 0:R-1, i in 0:n-1
        rhs = b[i+1]
        if i % 4 == 0
            rhs += 0.5 * z[k*m + i÷4 + 1]
            if k > 0
                pv = xs[(k-1)*m + (m - 1 - i÷4) + 1]
                rhs += 0.5 * Float64((pv > 0.0) - (pv < 0.0))
            end
        end
        diag = row_ptr[i+2]                 # 1-based position of the diagonal
        s = rhs
        for p in row_ptr[i+1]+1:diag-1
            s -= val[p] * x[col_idx[p] + 1]
        end
        x[i+1] = s / val[diag]
        i % 4 == 0 && (xs[k*m + i÷4 + 1] = x[i+1])
    end
    return nothing
end
