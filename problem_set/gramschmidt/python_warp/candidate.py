import warp as wp

wp.init()

# Four launches per column.
@wp.kernel
def column_norm(A: wp.array(dtype=wp.float64), R: wp.array(dtype=wp.float64), k: wp.int32, M: wp.int32, N: wp.int32):
    s = wp.float64(0.0)
    for i in range(M):
        a = A[i * N + k]
        s = s + a * a
    R[k * N + k] = wp.sqrt(s)

@wp.kernel
def scale_column(A: wp.array(dtype=wp.float64), Q: wp.array(dtype=wp.float64), R: wp.array(dtype=wp.float64), k: wp.int32, N: wp.int32):
    i = wp.tid()
    Q[i * N + k] = A[i * N + k] / R[k * N + k]

@wp.kernel
def project(A: wp.array(dtype=wp.float64), Q: wp.array(dtype=wp.float64), R: wp.array(dtype=wp.float64), k: wp.int32, M: wp.int32, N: wp.int32):
    c = wp.tid()
    j = k + 1 + c
    s = wp.float64(0.0)
    for i in range(M):
        s = s + Q[i * N + k] * A[i * N + j]
    R[k * N + j] = s

@wp.kernel
def subtract(A: wp.array(dtype=wp.float64), Q: wp.array(dtype=wp.float64), R: wp.array(dtype=wp.float64), k: wp.int32, N: wp.int32):
    i, c = wp.tid()
    j = k + 1 + c
    A[i * N + j] = A[i * N + j] - Q[i * N + k] * R[k * N + j]

def kernel(A, Q, R, N):
    M = A.shape[0]
    A = wp.array(ptr=A.data.ptr, shape=A.size, dtype=wp.float64, device="cuda:0")
    Q = wp.array(ptr=Q.data.ptr, shape=Q.size, dtype=wp.float64, device="cuda:0")
    R = wp.array(ptr=R.data.ptr, shape=R.size, dtype=wp.float64, device="cuda:0")
    for k in range(N):
        wp.launch(column_norm, dim=1, inputs=[A, R, k, M, N], device="cuda:0")
        wp.launch(scale_column, dim=M, inputs=[A, Q, R, k, N], device="cuda:0")
        if k + 1 < N:
            wp.launch(project, dim=N - k - 1, inputs=[A, Q, R, k, M, N], device="cuda:0")
            wp.launch(subtract, dim=(M, N - k - 1), inputs=[A, Q, R, k, N], device="cuda:0")
