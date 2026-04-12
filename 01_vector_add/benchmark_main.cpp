// benchmark_main.cpp — Combined benchmark: Scalar vs SIMD vs CUDA.
// Links against scalar_add.cpp, simd_add.cpp, and cuda_add.cu.
// Build via CMakeLists.txt: cmake .. && make benchmark

#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#include <cmath>

// Forward declarations (defined in their respective translation units)
void vector_add_scalar(const float*, const float*, float*, int);
void vector_add_avx2(const float*, const float*, float*, int);
extern "C" float vector_add_cuda(const float* a, const float* b, float* c, int n);

static double time_cpu(void (*fn)(const float*, const float*, float*, int),
                       const float* a, const float* b, float* c, int n, int iters)
{
    // Warm-up
    fn(a, b, c, n);
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) fn(a, b, c, n);
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
}

int main(int argc, char** argv)
{
    const int N     = (argc > 1) ? atoi(argv[1]) : 64'000'000;
    const int ITERS = (argc > 2) ? atoi(argv[2]) : 5;

    printf("=== Vector Addition Benchmark ===\n");
    printf("N = %d floats (%.1f MB per array)\n\n", N, N * sizeof(float) / 1e6);

    std::vector<float> a(N, 1.0f), b(N, 2.0f), c(N, 0.0f);

    // ---- Scalar ----
    double scalar_ms = time_cpu(vector_add_scalar, a.data(), b.data(), c.data(), N, ITERS);
    double scalar_gbs = 3.0 * N * sizeof(float) / scalar_ms / 1e6;
    printf("%-25s  %8.2f ms   %6.1f GB/s   %6.1f×\n",
           "Scalar (no SIMD)", scalar_ms, scalar_gbs, 1.0);

    // ---- SIMD AVX2 ----
    double simd_ms = time_cpu(vector_add_avx2, a.data(), b.data(), c.data(), N, ITERS);
    double simd_gbs = 3.0 * N * sizeof(float) / simd_ms / 1e6;
    printf("%-25s  %8.2f ms   %6.1f GB/s   %6.1f×\n",
           "SIMD AVX2 (8-wide)", simd_ms, simd_gbs, scalar_ms / simd_ms);

    // ---- CUDA ----
    double cuda_ms = 0.0;
    for (int i = 0; i < ITERS; ++i)
        cuda_ms += vector_add_cuda(a.data(), b.data(), c.data(), N);
    cuda_ms /= ITERS;
    double cuda_gbs = 3.0 * N * sizeof(float) / cuda_ms / 1e6;
    printf("%-25s  %8.2f ms   %6.1f GB/s   %6.1f×\n",
           "CUDA GPU (full RTT)", cuda_ms, cuda_gbs, scalar_ms / cuda_ms);

    printf("\nNote: CUDA timing includes H→D + kernel + D→H PCIe transfer.\n");

    // Correctness verification
    std::fill(c.begin(), c.end(), 0.0f);
    vector_add_scalar(a.data(), b.data(), c.data(), N);
    for (int i = 0; i < N; ++i) {
        if (fabsf(c[i] - 3.0f) > 1e-5f) {
            printf("SCALAR correctness FAIL at %d\n", i); return 1;
        }
    }

    std::fill(c.begin(), c.end(), 0.0f);
    vector_add_avx2(a.data(), b.data(), c.data(), N);
    for (int i = 0; i < N; ++i) {
        if (fabsf(c[i] - 3.0f) > 1e-5f) {
            printf("SIMD correctness FAIL at %d\n", i); return 1;
        }
    }

    printf("\nAll correctness checks passed.\n");
    return 0;
}