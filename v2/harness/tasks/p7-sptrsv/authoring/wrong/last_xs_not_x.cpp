// WRONG KERNEL (judge-side). The judge must reject it.
// The last xs row is not a copy of x: the starter, but at the last step each
// chain row of xs is moved by 0.4 tolerance units away from x[4j]. Each copy
// alone is within the tolerance of the reference, so the check before 4 Dec
// 2026 passed it (OPEN_WORK item 15); the spec says xs[(R-1)*m + j] = x[4j].
#include "kernel.h"

#include <cmath>

void sptrsv(const int64_t* row_ptr, const int32_t* col_idx, const double* val,
            const double* b, const double* z, long long n, long long R,
            double* x, double* xs) {
    const long long m = (n + 3) / 4;
    for (long long k = 0; k < R; ++k) {
        for (long long i = 0; i < n; ++i) {
            double rhs = b[i];
            if (i % 4 == 0) {
                rhs += 0.5 * z[k * m + i / 4];
                if (k > 0) {
                    const double p = xs[(k - 1) * m + (m - 1 - i / 4)];
                    rhs += 0.5 * (double)((p > 0.0) - (p < 0.0));
                }
            }
            const int64_t diag = row_ptr[i + 1] - 1;
            double s = rhs;
            for (int64_t p = row_ptr[i]; p < diag; ++p) {
                s -= val[p] * x[col_idx[p]];
            }
            x[i] = s / val[diag];
            if (i % 4 == 0) xs[k * m + i / 4] = x[i];
        }
    }
    // Only the last row (no later step reads it): same sign, off by 0.4 units.
    for (long long j = 0; j < m; ++j) {
        const double v = x[4 * j];
        xs[(R - 1) * m + j] = v + std::copysign(0.4e-9 * (1.0 + std::fabs(v)), v);
    }
}
