// matmul_cpu.cpp — CPU baseline matrix multiplication (triple loop).
// O(N^3) naive implementation used as the reference for GPU speedup measurement.

#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#include <cmath>

void matmul_cpu(const float* __restrict__ A,
                const float* __restrict__ B,
                float* __restrict__ C,
                int N)
{
    for (int row = 0; row < N; ++row) {
        for (int col = 0; col < N; ++col) {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k) {
                sum += A[row * N + k] * B[k * N + col];
            }
            C[row * N + col] = sum;
        }
    }
}

// Row-major access pattern: transpose B for better cache behaviour.
// Reduces cache misses from O(N^3) column reads to O(N^2) sequential reads.
void matmul_cpu_transposed(const float* __restrict__ A,
                           const float* __restrict__ B,
                           float* __restrict__ C,
                           int N)
{
    // Allocate and transpose B
    std::vector<float> BT(N * N);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            BT[j * N + i] = B[i * N + j];

    for (int row = 0; row < N; ++row) {
        for (int col = 0; col < N; ++col) {
            float sum = 0.0f;
            const float* ar = A  + row * N;
            const float* bt = BT.data() + col * N;
            for (int k = 0; k < N; ++k) sum += ar[k] * bt[k];
            C[row * N + col] = sum;
        }
    }
}

#ifdef STANDALONE_CPU_MATMUL
int main(int argc, char** argv)
{
    const int N = (argc > 1) ? atoi(argv[1]) : 512;
    printf("CPU matmul N=%d\n", N);

    std::vector<float> A(N*N, 1.0f), B(N*N, 1.0f), C(N*N, 0.0f);

    auto t0 = std::chrono::high_resolution_clock::now();
    matmul_cpu(A.data(), B.data(), C.data(), N);
    auto t1 = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(t1-t0).count();
    double gflops = 2.0 * N * N * N / ms / 1e6;
    printf("Time: %.2f ms  (%.2f GFLOP/s)\n", ms, gflops);

    // Verify: each element of C should equal N (since all A,B = 1)
    for (int i = 0; i < 5; ++i)
        if (fabsf(C[i] - (float)N) > 0.5f) {
            printf("ERROR at %d: %.1f != %.1f\n", i, C[i], (float)N);
            return 1;
        }
    printf("Correctness OK.\n");
    return 0;
}
#endif