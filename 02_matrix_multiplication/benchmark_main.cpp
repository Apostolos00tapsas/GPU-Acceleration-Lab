// benchmark_main.cpp — Combined benchmark: CPU vs CUDA naive vs CUDA tiled.

#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#include <cmath>

// Forward declarations
void   matmul_cpu(const float*, const float*, float*, int);
extern "C" float matmul_naive_gpu(const float* A, const float* B, float* C, int N);
extern "C" float matmul_tiled_gpu(const float* A, const float* B, float* C, int N);

int main(int argc, char** argv)
{
    const int N = (argc > 1) ? atoi(argv[1]) : 1024;
    printf("=== Matrix Multiplication Benchmark ===\n");
    printf("N = %d  (%d x %d matrices, %.1f MB each)\n\n",
           N, N, N, (float)N*N*sizeof(float)/1e6);

    std::vector<float> A(N*N, 1.0f), B(N*N, 1.0f), C(N*N, 0.0f);

    double cpu_ms = 0.0;
    if (N <= 1024) {
        auto t0 = std::chrono::high_resolution_clock::now();
        matmul_cpu(A.data(), B.data(), C.data(), N);
        auto t1 = std::chrono::high_resolution_clock::now();
        cpu_ms = std::chrono::duration<double,std::milli>(t1-t0).count();
        double gflops = 2.0*N*N*N/cpu_ms/1e6;
        printf("%-30s  %8.2f ms   %6.2f GFLOP/s   %6.1f×\n",
               "CPU triple loop", cpu_ms, gflops, 1.0);
    } else {
        printf("(Skipping CPU for N>1024 — too slow)\n");
        cpu_ms = -1.0;
    }

    std::fill(C.begin(), C.end(), 0.0f);
    float naive_ms = matmul_naive_gpu(A.data(), B.data(), C.data(), N);
    double naive_gflops = 2.0*N*N*N/naive_ms/1e6;
    double naive_sx = (cpu_ms > 0) ? cpu_ms / naive_ms : -1.0;
    printf("%-30s  %8.2f ms   %6.2f GFLOP/s   %6.1f×\n",
           "CUDA naive (global mem)", naive_ms, naive_gflops, naive_sx);

    std::fill(C.begin(), C.end(), 0.0f);
    float tiled_ms = matmul_tiled_gpu(A.data(), B.data(), C.data(), N);
    double tiled_gflops = 2.0*N*N*N/tiled_ms/1e6;
    double tiled_sx_cpu   = (cpu_ms > 0) ? cpu_ms / tiled_ms : -1.0;
    double tiled_sx_naive = naive_ms / tiled_ms;
    printf("%-30s  %8.2f ms   %6.2f GFLOP/s   %6.1f× (vs CPU) / %4.1f× (vs naive)\n",
           "CUDA tiled (shared mem)", tiled_ms, tiled_gflops,
           tiled_sx_cpu, tiled_sx_naive);

    printf("\nShared memory speedup over naive: %.1f×  (TILE_SIZE=16 → 16× fewer global reads)\n",
           tiled_sx_naive);

    // Correctness
    for (int i = 0; i < 10; ++i)
        if (fabsf(C[i] - (float)N) > 0.5f) {
            printf("ERROR at %d\n", i); return 1;
        }
    printf("\nCorrectness check passed.\n");
    return 0;
}