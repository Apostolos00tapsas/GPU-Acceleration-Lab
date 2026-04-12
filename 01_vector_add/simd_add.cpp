// simd_add.cpp — AVX2 SIMD implementation of vector addition.
//
// Uses Intel AVX2 intrinsics (_mm256_*) to process 8 single-precision
// floats per instruction — a direct parallel to the IBM AltiVec/VSX
// (vec_add) migration work done for the Hyperscan ppc64le port.
//
// Compile: g++ -O2 -mavx2 -DSTANDALONE_SIMD simd_add.cpp -o simd_add

#include <immintrin.h>   // AVX2 intrinsics
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>

// Process 8 floats per AVX2 instruction.
// Tail elements (n % 8 != 0) fall through to the scalar remainder loop.
void vector_add_avx2(const float* __restrict__ a,
                     const float* __restrict__ b,
                     float* __restrict__ c,
                     int n)
{
    int i = 0;
    // Main vectorised loop — 8-wide
    for (; i <= n - 8; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);   // load 8 floats from a
        __m256 vb = _mm256_loadu_ps(b + i);   // load 8 floats from b
        __m256 vc = _mm256_add_ps(va, vb);    // 8-wide float add
        _mm256_storeu_ps(c + i, vc);          // store result
    }
    // Scalar remainder for non-multiple-of-8 lengths
    for (; i < n; ++i) {
        c[i] = a[i] + b[i];
    }
}

// AVX-512 variant — 16 floats per instruction (if supported by CPU).
// Guarded by __AVX512F__ so it compiles cleanly on AVX2-only hardware.
#ifdef __AVX512F__
void vector_add_avx512(const float* __restrict__ a,
                       const float* __restrict__ b,
                       float* __restrict__ c,
                       int n)
{
    int i = 0;
    for (; i <= n - 16; i += 16) {
        __m512 va = _mm512_loadu_ps(a + i);
        __m512 vb = _mm512_loadu_ps(b + i);
        _mm512_storeu_ps(c + i, _mm512_add_ps(va, vb));
    }
    for (; i < n; ++i) c[i] = a[i] + b[i];
}
#endif

#ifdef STANDALONE_SIMD
int main(int argc, char** argv)
{
    const int N = (argc > 1) ? atoi(argv[1]) : 64'000'000;

    std::vector<float> a(N, 1.0f), b(N, 2.0f), c(N);

    // Warm-up
    vector_add_avx2(a.data(), b.data(), c.data(), N);

    const int ITERS = 5;
    double total_ms = 0.0;
    for (int iter = 0; iter < ITERS; ++iter) {
        auto t0 = std::chrono::high_resolution_clock::now();
        vector_add_avx2(a.data(), b.data(), c.data(), N);
        auto t1 = std::chrono::high_resolution_clock::now();
        total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    printf("[SIMD AVX2]  N=%d  avg=%.2f ms  (%.1f GB/s)\n",
           N, total_ms / ITERS,
           3.0 * N * sizeof(float) / (total_ms / ITERS) / 1e6);

    // Correctness spot-check
    for (int i = 0; i < 10; ++i) {
        if (c[i] != 3.0f) { printf("ERROR at index %d\n", i); return 1; }
    }
    return 0;
}
#endif