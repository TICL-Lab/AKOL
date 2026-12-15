import warp as wp

wp.init()

# One launch per diagonal, j = i + d.
@wp.kernel
def diagonal(seq: wp.array(dtype=wp.int32), table: wp.array(dtype=wp.int32), d: wp.int32, N: wp.int32, complement_sum: wp.int32, bonus: wp.int32):
    i = wp.tid()
    j = i + d
    pair = wp.int32(seq[i]) + wp.int32(seq[j])
    gain = wp.int32(wp.where(pair == complement_sum, bonus, 0))
    best = int(wp.max(table[i * N + j], table[i * N + j - 1]))
    best = wp.max(best, table[(i + 1) * N + j])
    best = wp.max(best, table[(i + 1) * N + j - 1] + gain)
    for m in range(1, d):
        best = wp.max(best, table[i * N + i + m] + table[(i + m + 1) * N + j])
    table[i * N + j] = best

def nussinov(N, seq, table, complement_sum, pair_bonus):
    seq = wp.array(ptr=seq.data.ptr, shape=seq.size, dtype=wp.int32, device="cuda:0")
    table = wp.array(ptr=table.data.ptr, shape=table.size, dtype=wp.int32, device="cuda:0")
    if 1 < N:
        wp.launch(diagonal, dim=N - 1, inputs=[seq, table, 1, N, complement_sum, 0], device="cuda:0")
    for d in range(2, N):
        wp.launch(diagonal, dim=N - d, inputs=[seq, table, d, N, complement_sum, pair_bonus], device="cuda:0")
