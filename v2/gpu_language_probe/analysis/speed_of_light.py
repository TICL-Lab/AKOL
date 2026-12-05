"""Speed-of-light (lower-bound) time per timed input, T4, and each kernel's fraction of it.
Assumptions (T4 datasheet; not measured): DRAM 320 GB/s, FP64 0.25 TFLOP/s,
one dependent global-memory round trip >= 0.2 us (L2-hit latency ~300 cycles @ 1.59 GHz).
Run from this folder: python analysis/speed_of_light.py . results/run1_results.jsonl results/run2_results.jsonl
(needs numpy). P6 is timed from run 1, P7 from run 2 (run 2 resized P7 to fit a T4)."""
import sys, json, math, collections as C, statistics as st
import numpy as np
sys.path.insert(0, sys.argv[1])           # langprobe dir
BW, FP64, LAT = 320e9, 0.25e12, 0.2e-6
from tasks.p7 import task as T7, oracle as O7

def sol_p6(s):
    npart, cells = s['npart'], s['nx']*s['ny']*s['nz']
    t_mem = (36*npart + 8*cells) / BW        # read particles once, write rho once
    t_fp = 30*npart / FP64                   # ~30 FP64 ops per particle (8 corner weights x q)
    return max(t_mem, t_fp), 'mem' if t_mem >= t_fp else 'fp64'

def sol_p7(case, seed):
    inp, _, _ = O7.sample(np.random.default_rng(seed), case['sizes'])
    rp, ci = inp['row_ptr'], inp['col_idx']; n = rp.size - 1; R = inp['z'].shape[0]; nnz = int(rp[-1])
    m = (n + 3)//4
    fin_prev = None; path = 0
    for k in range(R):                       # exact longest dependency path across the R chained solves
        fin = np.zeros(n, np.int64)
        for i in range(n):
            a, b = rp[i], rp[i+1]-1          # off-diagonal entries
            t = fin[ci[a:b]].max()+1 if b > a else 1
            if k and i % 4 == 0:             # chain row depends on mirrored chain row of previous step
                t = max(t, fin_prev[4*(m-1-i//4)] + 1)
            fin[i] = t
        path = int(fin.max()); fin_prev = fin
    t_lat = path * LAT
    t_mem = R * (12*nnz + 8*(n+1) + 16*n) / BW
    return max(t_lat, t_mem), ('latency' if t_lat >= t_mem else 'mem'), path, nnz, n, R

sol = {}
rows1 = [json.loads(l) for l in open(sys.argv[2])]   # run 1: P6
rows2 = [json.loads(l) for l in open(sys.argv[3])]   # run 2: P7
for r in rows1:
    if r['task']=='p6' and r.get('timed') and r['case'] not in sol:
        sol[('p6', r['case'])] = sol_p6(r['sizes'])
for i, case in enumerate(T7.case_list()):
    if case['timed']:
        t, lim, path, nnz, n, R = sol_p7(case, 1000+i)
        sol[('p7', case['name'])] = (t, lim)
        print(f"p7 {case['name']:8s} n={n} R={R} nnz={nnz} longest path={path} rows -> SOL {t*1e3:.3f} ms ({lim})", file=sys.stderr)
for k, v in sol.items():
    if k[0]=='p6': print(f"p6 {k[1]:8s} SOL {v[0]*1e3:.3f} ms ({v[1]})", file=sys.stderr)

frac = C.defaultdict(list); start = {}
for task, rows in (('p6', rows1), ('p7', rows2)):
    for r in rows:
        if r['task']!=task or not r.get('timed') or r.get('base_event_ms') is None: continue
        s = sol[(task, r['case'])][0]*1e3
        start[(task, r['lang'], r['case'])] = s / r['base_event_ms']
        if r['model']!='starter' and r.get('correct') and r.get('cand_event_ms'):
            frac[(task, r['lang'], r['model'], r['rep'])].append(s / r['cand_event_ms'])
gm = lambda v: math.exp(sum(map(math.log, v))/len(v))
print("\n% of speed of light (geomean over the 5 timed inputs; kernel median, best)")
for task in ('p6','p7'):
    for lang in ('cuda','triton','julia'):
        st_ = [v for (t,l,c),v in start.items() if t==task and l==lang]
        ks = {k: gm(v) for k, v in frac.items() if k[0]==task and k[1]==lang}
        line = f"{task} {lang:6s} starter {100*gm(st_):5.1f}%" if st_ else f"{task} {lang:6s} starter   n/a "
        for m in ('haiku','opus'):
            v = [x for k,x in ks.items() if k[2]==m]
            line += f" | {m} n={len(v)} " + (f"med {100*st.median(v):5.1f}% best {100*max(v):5.1f}%" if v else "-")
        print(line)
print("\nper input, starter % of SOL:")
for k in sorted(start): print(k, f"{100*start[k]:.1f}%")
