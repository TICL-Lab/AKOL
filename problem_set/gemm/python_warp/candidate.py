import warp as wp

wp.init()


# One thread per element of C.
@wp.kernel
def gemm_kernel(A: wp.array2d(dtype=wp.float64), B: wp.array2d(dtype=wp.float64), C: wp.array2d(dtype=wp.float64), NK: wp.int32, alpha: wp.float64, beta: wp.float64):
    i, j = wp.tid()
    s = wp.float64(0.0)
    for k in range(NK):
        s += A[i, k] * B[k, j]
    C[i, j] = beta * C[i, j] + alpha * s


def kernel(alpha, beta, C, A, B):
    a, b, c = (wp.array(ptr=x.data.ptr, shape=x.shape, dtype=wp.float64, device="cuda:0") for x in (A, B, C))
    wp.launch(gemm_kernel, dim=C.shape, inputs=[a, b, c, A.shape[1], alpha, beta], device="cuda:0")
