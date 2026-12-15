import warp as wp

wp.init()

# One thread per interior cell, one launch per sweep.
@wp.kernel
def sweep(A: wp.array(dtype=wp.float64), B: wp.array(dtype=wp.float64), N: wp.int32):
    i, j = wp.tid()
    p = (i + 1) * N + j + 1
    B[p] = wp.float64(0.2) * (A[p] + A[p - 1] + A[p + 1] + A[p + N] + A[p - N])

def kernel(TSTEPS, A, B):
    N = A.shape[0]
    A = wp.array(ptr=A.data.ptr, shape=A.size, dtype=wp.float64, device="cuda:0")
    B = wp.array(ptr=B.data.ptr, shape=B.size, dtype=wp.float64, device="cuda:0")
    for t in range(TSTEPS):
        wp.launch(sweep, dim=(N - 2, N - 2), inputs=[A, B, N], device="cuda:0")
        wp.launch(sweep, dim=(N - 2, N - 2), inputs=[B, A, N], device="cuda:0")
