// Fact 4 (CUDA C++): per-launch cost of an empty kernel, median over many launches.
// "async": host time of the launch call alone (enqueue cost; queue drained every 1000 launches).
// "sync":  launch + cudaDeviceSynchronize round trip.
// "loop":  total time of 10000 back-to-back launches / 10000 (throughput, incl. final sync).
#include <cstdio>
#include <chrono>
#include <vector>
#include <algorithm>
__global__ void empty() {}
__global__ void trivial(float* x) { x[threadIdx.x] += 1.0f; }
using clk = std::chrono::steady_clock;
static double us(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
template <class F> void bench(const char* name, F launch) {
    const int n = 20000;
    for (int i = 0; i < 1000; ++i) launch();
    cudaDeviceSynchronize();
    std::vector<double> a, s;
    for (int i = 0; i < n; ++i) {
        auto t0 = clk::now(); launch(); auto t1 = clk::now(); a.push_back(us(t0, t1));
        if (i % 1000 == 999) cudaDeviceSynchronize();
    }
    cudaDeviceSynchronize();
    for (int i = 0; i < n; ++i) {
        auto t0 = clk::now(); launch(); cudaDeviceSynchronize(); auto t1 = clk::now(); s.push_back(us(t0, t1));
    }
    auto t0 = clk::now();
    for (int i = 0; i < 10000; ++i) launch();
    cudaDeviceSynchronize();
    double loop = us(t0, clk::now()) / 10000;
    printf("CUDA C++ %-8s median async(launch only) %.2f us | median launch+sync %.2f us | loop throughput %.2f us/launch\n",
           name, median(a), median(s), loop);
}
int main() {
    float* x; cudaMalloc(&x, 1024 * sizeof(float)); cudaMemset(x, 0, 1024 * sizeof(float));
    bench("empty", [] { empty<<<1, 1>>>(); });
    bench("trivial", [x] { trivial<<<1, 256>>>(x); });
    printf("last error: %s\n", cudaGetErrorString(cudaGetLastError()));
}
