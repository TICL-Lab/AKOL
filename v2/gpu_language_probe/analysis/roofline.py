"""Roofline and feasible-time estimates for the probe's two tasks, from ceilings measured on the judge GPU.

Usage (from v2/gpu_language_probe):
    python analysis/roofline.py . results/ceilings_t4.jsonl results/run1_results.jsonl results/run2_results.jsonl
Needs numpy (P7 inputs are rebuilt with the task's own generator to get their dependency chains).

Three numbers per timed input:
  roofline  max(flops / FP64 peak, compulsory bytes / DRAM bandwidth): the classic bound. Compulsory
            bytes = every input read once and every output written once over the whole timed call
            (EXPERIMENT_DESIGN.md section 4.3). Flops and bytes are the task.yaml formulas, except that
            P7's matrix is counted once per call, not once per solve (it is the same matrix).
  feasible  the roofline plus the ceiling that binds this kernel's structure, measured on the GPU:
            P6: the eight double-precision additions per particle, done either as global atomics
                (rate measured for the input's access pattern) or after binning particles by cell
                (an estimated sort, then additions in shared memory); the faster of the two counts.
            P7: (a) rows that must wait on one another, times the measured cost of one hand-off
                between thread blocks (store, fence, the other block sees the flag); (b) the matrix
                re-read for every solve, from L2 if it fits there, else from DRAM.
            'Feasible' is an estimate of what a very good kernel could reach, not a proof.
  measured  each kernel's time; reported as % of feasible and % of roofline.
"""
import sys, json, math, statistics as st, collections as C
import numpy as np

root = sys.argv[1]; sys.path.insert(0, root)
ceil = {}
dev = {}
for l in open(sys.argv[2]):
    r = json.loads(l)
    if 'test' in r and 'error' not in r: ceil[r['test']] = r
    if 'device' in r: dev = r
BW = ceil['dram_copy']['bytes_per_s']; L2BW = ceil['l2_read']['bytes_per_s']; FP = ceil['fp64_fma']['flop_per_s']
HAND = ceil['handoff']['seconds_per_handoff']; L2SIZE = dev.get('l2_bytes', 4 << 20)
A = {k: ceil[k]['atomics_per_s'] for k in ceil if k.startswith('atomic')}
RIDGE = FP / BW

def p6(s, case):
    N, C_ = s['npart'], s['nx'] * s['ny'] * s['nz']
    flops, byts = 31 * N, 36 * N + 8 * C_
    roof = max(flops / FP, byts / BW)
    # global atomics: rate depends on how scattered the cells are. uniform/sparse: random over the grid;
    # clouds/dense: many particles share few cells (closer to same-cell contention); sorted: neighbours.
    pat = {'uniform': 'atomic_random_24MiB', 'sparse': 'atomic_random_24MiB',
           'clouds': 'atomic_warp_same_cell', 'dense': 'atomic_warp_same_cell',
           'sorted': 'atomic_random_512KiB'}[case]
    t_global = max(roof, 8 * N / A[pat])
    # binning: radix sort of (cell, index) pairs, about 3 passes, each reading the 4 B keys once to count and moving 8 B key+index pairs (read+write): 60 B/particle,
    # plus a gather of the particle data in sorted order (36 B again), then shared-memory additions.
    t_bin = max(flops / FP, (byts + 96 * N) / BW, 8 * N / A['atomic_shared_bins'])
    return roof, min(t_global, t_bin), flops / byts, ('global atomics' if t_global <= t_bin else 'bin first')

def p7(case, seed):
    from tasks.p7 import oracle as O7
    inp, _, _ = O7.sample(np.random.default_rng(seed), case['sizes'])
    rp, ci = inp['row_ptr'], inp['col_idx']; n = rp.size - 1; R = inp['z'].shape[0]; nnz = int(rp[-1]); m = (n + 3) // 4
    fin_prev, path = None, 0
    for k in range(R):  # longest chain of rows that must wait for one another, over all R chained solves
        fin = np.zeros(n, np.int64)
        for i in range(n):
            a, b = rp[i], rp[i + 1] - 1
            t = fin[ci[a:b]].max() + 1 if b > a else 1
            if k and i % 4 == 0: t = max(t, fin_prev[4 * (m - 1 - i // 4)] + 1)
            fin[i] = t
        path, fin_prev = int(fin.max()), fin
    M = 12 * nnz + 8 * (n + 1)
    flops, byts = 2 * nnz * R, M + 16 * n + 16 * R * m
    roof = max(flops / FP, byts / BW)
    reread = (R - 1) * M / (L2BW if M <= L2SIZE else BW)
    t_dep = path * HAND
    feas = max(roof, byts / BW + reread, t_dep)
    lim = 'dependency chain' if t_dep >= byts / BW + reread else 'memory'
    return roof, feas, flops / byts, lim, dict(n=n, nnz=nnz, R=R, path=path, matrix_MB=round(M / 1e6, 2))

bound = {}
rows1 = [json.loads(l) for l in open(sys.argv[3])]
rows2 = [json.loads(l) for l in open(sys.argv[4])]
print(f"Ceilings ({dev.get('device')}): DRAM {BW/1e9:.0f} GB/s, L2 {L2BW/1e9:.0f} GB/s, FP64 {FP/1e9:.0f} GFLOP/s "
      f"(ridge {RIDGE:.2f} flop/byte), hand-off {HAND*1e6:.2f} us, atomics/s: " +
      ", ".join(f"{k[7:]} {v/1e9:.2f}e9" for k, v in A.items()))
for r in rows1:
    if r['task'] == 'p6' and r.get('timed') and ('p6', r['case']) not in bound:
        bound[('p6', r['case'])] = p6(r['sizes'], r['case'])
from tasks.p7 import task as T7
info = {}
for i, case in enumerate(T7.case_list()):
    if case['timed']:
        roof, feas, ai, lim, inf = p7(case, 1000 + i)
        bound[('p7', case['name'])] = (roof, feas, ai, lim); info[case['name']] = inf

print("\nPer input: arithmetic intensity, roofline and feasible time, what limits it, and the CUDA C++ starter")
start = {}
for task, rows in (('p6', rows1), ('p7', rows2)):
    for r in rows:
        if r['task'] == task and r.get('timed') and r['model'] == 'starter' and r.get('base_event_ms'):
            start[(task, r['lang'], r['case'])] = r['base_event_ms'] / 1e3
for (task, case), (roof, feas, ai, lim) in bound.items():
    s = start.get((task, 'cuda', case))
    print(f"{task} {case:8s} AI {ai:5.2f} flop/B  roofline {roof*1e3:7.3f} ms  feasible {feas*1e3:7.3f} ms ({lim})"
          + (f"  starter {s*1e3:8.3f} ms = {100*feas/s:5.1f}% of feasible" if s else "")
          + (f"  {info[case]}" if task == 'p7' else ""))

gm = lambda v: math.exp(sum(map(math.log, v)) / len(v))
fr = C.defaultdict(list)
for task, rows in (('p6', rows1), ('p7', rows2)):
    for r in rows:
        if r['task'] != task or not r.get('timed') or r['model'] == 'starter' or not r.get('correct') or not r.get('cand_event_ms'):
            continue
        roof, feas, _, _ = bound[(task, r['case'])]
        fr[(task, r['lang'], r['model'], r['rep'])].append(feas / (r['cand_event_ms'] / 1e3))
print("\n% of feasible time (per kernel: geometric mean over the timed inputs it got right): median (best), n kernels")
for task in ('p6', 'p7'):
    for lang in ('cuda', 'triton', 'julia'):
        st_ = [bound[(task, c)][1] / t for (tk, l, c), t in start.items() if tk == task and l == lang]
        line = f"{task} {lang:6s} starter " + (f"{100*gm(st_):5.1f}%" if st_ else "  n/a ")
        for mdl in ('haiku', 'opus'):
            v = [gm(x) for k, x in fr.items() if k[0] == task and k[1] == lang and k[2] == mdl]
            line += f" | {mdl} " + (f"{100*st.median(v):5.1f}% ({100*max(v):5.1f}%) n={len(v)}" if v else "-")
        print(line)
