# Fact 4 (Triton): per-launch cost of an empty / trivial kernel from Python, median over many launches.
import time, statistics, torch, triton, triton.language as tl

@triton.jit
def empty_k(x):
    pass

@triton.jit
def trivial_k(x, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK)
    tl.store(x + o, tl.load(x + o) + 1.0)

x = torch.zeros(1024, device="cuda")

def bench(name, launch, n=20000):
    for _ in range(1000): launch()
    torch.cuda.synchronize()
    a = []
    for i in range(n):
        t0 = time.perf_counter(); launch(); a.append((time.perf_counter() - t0) * 1e6)
        if i % 1000 == 999: torch.cuda.synchronize()
    torch.cuda.synchronize()
    s = []
    for _ in range(n):
        t0 = time.perf_counter(); launch(); torch.cuda.synchronize(); s.append((time.perf_counter() - t0) * 1e6)
    t0 = time.perf_counter()
    for _ in range(10000): launch()
    torch.cuda.synchronize()
    loop = (time.perf_counter() - t0) * 1e6 / 10000
    print(f"Triton {name:8s} median async(launch only) {statistics.median(a):.2f} us | median launch+sync {statistics.median(s):.2f} us | loop throughput {loop:.2f} us/launch")

bench("empty", lambda: empty_k[(1,)](x))
bench("trivial", lambda: trivial_k[(1,)](x, 256))
# reference: torch empty sync round trip
s = []
for _ in range(5000):
    t0 = time.perf_counter(); torch.cuda.synchronize(); s.append((time.perf_counter() - t0) * 1e6)
print(f"bare torch.cuda.synchronize() median {statistics.median(s):.2f} us")
