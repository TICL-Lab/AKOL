import warp as wp

wp.init()

# Solve one unknown, then remove it from every later row.
@wp.kernel
def copy_vector(b: wp.array(dtype=wp.float64), r: wp.array(dtype=wp.float64)):
    i = wp.tid()
    r[i] = b[i]

@wp.kernel
def solve_row(L: wp.array(dtype=wp.float64), r: wp.array(dtype=wp.float64), x: wp.array(dtype=wp.float64), j: wp.int32, N: wp.int32):
    x[j] = r[j] / L[j * N + j]

@wp.kernel
def eliminate(L: wp.array(dtype=wp.float64), r: wp.array(dtype=wp.float64), x: wp.array(dtype=wp.float64), j: wp.int32, N: wp.int32):
    c = wp.tid()
    i = j + 1 + c
    r[i] = r[i] - L[i * N + j] * x[j]

def kernel(L, x, b, N):
    L = wp.array(ptr=L.data.ptr, shape=L.size, dtype=wp.float64, device="cuda:0")
    b = wp.array(ptr=b.data.ptr, shape=b.size, dtype=wp.float64, device="cuda:0")
    x = wp.array(ptr=x.data.ptr, shape=x.size, dtype=wp.float64, device="cuda:0")
    r = wp.empty(N, dtype=wp.float64, device="cuda:0")
    wp.launch(copy_vector, dim=N, inputs=[b, r], device="cuda:0")
    for j in range(N):
        wp.launch(solve_row, dim=1, inputs=[L, r, x, j, N], device="cuda:0")
        if j + 1 < N:
            wp.launch(eliminate, dim=N - j - 1, inputs=[L, r, x, j, N], device="cuda:0")
