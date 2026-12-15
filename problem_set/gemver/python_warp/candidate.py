import warp as wp

wp.init()

# One launch per line of the definition.
@wp.kernel
def rank_two_update(A: wp.array(dtype=wp.float64), u1: wp.array(dtype=wp.float64), u2: wp.array(dtype=wp.float64), v1: wp.array(dtype=wp.float64), v2: wp.array(dtype=wp.float64), N: wp.int32):
    i, j = wp.tid()
    A[i * N + j] = A[i * N + j] + u1[i] * v1[j] + u2[i] * v2[j]

@wp.kernel
def transposed_product(A: wp.array(dtype=wp.float64), x: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64), z: wp.array(dtype=wp.float64), N: wp.int32, beta: wp.float64):
    i = wp.tid()
    s = wp.float64(0.0)
    for j in range(N):
        s = s + A[j * N + i] * y[j]
    x[i] = x[i] + beta * s + z[i]

@wp.kernel
def product(A: wp.array(dtype=wp.float64), w: wp.array(dtype=wp.float64), x: wp.array(dtype=wp.float64), N: wp.int32, alpha: wp.float64):
    i = wp.tid()
    s = wp.float64(0.0)
    for j in range(N):
        s = s + A[i * N + j] * x[j]
    w[i] = w[i] + alpha * s

def kernel(alpha, beta, A, u1, v1, u2, v2, w, x, y, z):
    N = A.shape[0]
    A = wp.array(ptr=A.data.ptr, shape=A.size, dtype=wp.float64, device="cuda:0")
    u1 = wp.array(ptr=u1.data.ptr, shape=u1.size, dtype=wp.float64, device="cuda:0")
    u2 = wp.array(ptr=u2.data.ptr, shape=u2.size, dtype=wp.float64, device="cuda:0")
    v1 = wp.array(ptr=v1.data.ptr, shape=v1.size, dtype=wp.float64, device="cuda:0")
    v2 = wp.array(ptr=v2.data.ptr, shape=v2.size, dtype=wp.float64, device="cuda:0")
    w = wp.array(ptr=w.data.ptr, shape=w.size, dtype=wp.float64, device="cuda:0")
    x = wp.array(ptr=x.data.ptr, shape=x.size, dtype=wp.float64, device="cuda:0")
    y = wp.array(ptr=y.data.ptr, shape=y.size, dtype=wp.float64, device="cuda:0")
    z = wp.array(ptr=z.data.ptr, shape=z.size, dtype=wp.float64, device="cuda:0")
    wp.launch(rank_two_update, dim=(N, N), inputs=[A, u1, u2, v1, v2, N], device="cuda:0")
    wp.launch(transposed_product, dim=N, inputs=[A, x, y, z, N, beta], device="cuda:0")
    wp.launch(product, dim=N, inputs=[A, w, x, N, alpha], device="cuda:0")
