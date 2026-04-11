// scalar_add.cpp — Baseline scalar implementation of vector addition.
// Compiler auto-vectorisation is intentionally disabled via pragmas
// and volatile reads so the benchmark reflects true scalar performance.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>

// Prevent the compiler from auto-vectorising this loop.
#pragma GCC optimize("no-tree-vectorize")

void vector_add_scalar(const float* __restrict__ a,
                       const float* __restrict__ b,
                       float* __restrict__ c,
                       int n)
{
    for (int i = 0; i < n; ++i) {
        c[i] = a[i] + b[i];
    }
}

#ifdef STANDALONE_SCALAR
int main(int argc, char** argv)
{
    const int N = (argc > 1) ? atoi(argv[1]) : 64'000'000;

    std::vector<float> a(N, 1.0f), b(N, 2.0f), c(N);

    // Warm-up
    vector_add_scalar(a.data(), b.data(), c.data(), N);

    const int ITERS = 5;
    double total_ms = 0.0;
    for (int iter = 0; iter < ITERS; ++iter) {
        auto t0 = std::chrono::high_resolution_clock::now();
        vector_add_scalar(a.data(), b.data(), c.data(), N);
        auto t1 = std::chrono::high_resolution_clock::now();
        total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    printf("[Scalar]  N=%d  avg=%.2f ms  (%.1f GB/s)\n",
           N, total_ms / ITERS,
           3.0 * N * sizeof(float) / (total_ms / ITERS) / 1e6);

    // Correctness spot-check
    for (int i = 0; i < 10; ++i) {
        if (c[i] != 3.0f) { printf("ERROR at index %d\n", i); return 1; }
    }
    return 0;
}
#endif