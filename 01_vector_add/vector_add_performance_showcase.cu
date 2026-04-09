#include <iostream>
#include <vector>
#include <chrono>
#include <immintrin.h>   
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/transform.h>

#define N 1000000

// ==============================
// CPU SCALAR
// ==============================
void vectorAddCPU(const float* A, const float* B, float* C) {
    for (int i = 0; i < N; i++) {
        C[i] = A[i] + B[i];
    }
}

// ==============================
// SSE (128-bit)
// ==============================
void vectorAddSSE(const float* A, const float* B, float* C) {
    int i = 0;
    for (; i <= N - 4; i += 4) {
        __m128 a = _mm_loadu_ps(&A[i]);
        __m128 b = _mm_loadu_ps(&B[i]);
        __m128 c = _mm_add_ps(a, b);
        _mm_storeu_ps(&C[i], c);
    }
    for (; i < N; i++) C[i] = A[i] + B[i];
}

// ==============================
// AVX (256-bit)
// ==============================
void vectorAddAVX(const float* A, const float* B, float* C) {
    int i = 0;
    for (; i <= N - 8; i += 8) {
        __m256 a = _mm256_loadu_ps(&A[i]);
        __m256 b = _mm256_loadu_ps(&B[i]);
        __m256 c = _mm256_add_ps(a, b);
        _mm256_storeu_ps(&C[i], c);
    }
    for (; i < N; i++) C[i] = A[i] + B[i];
}

// ==============================
// AVX-512 (512-bit)
// ==============================
void vectorAddAVX512(const float* A, const float* B, float* C) {
#ifdef __AVX512F__
    int i = 0;
    for (; i <= N - 16; i += 16) {
        __m512 a = _mm512_loadu_ps(&A[i]);
        __m512 b = _mm512_loadu_ps(&B[i]);
        __m512 c = _mm512_add_ps(a, b);
        _mm512_storeu_ps(&C[i], c);
    }
    for (; i < N; i++) C[i] = A[i] + B[i];
#else
    std::cout << "AVX-512 not supported on this CPU\n";
#endif
}

// ==============================
// CUDA KERNEL
// ==============================
__global__ void vectorAddGPU(float* A, float* B, float* C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}

// ==============================
// THRUST FUNCTOR
// ==============================
struct AddFunctor {
    __host__ __device__
    float operator()(const float& a, const float& b) const {
        return a + b;
    }
};

// ==============================
// BENCHMARK HELPER
// ==============================
template<typename Func>
double benchmark(Func f) {
    auto start = std::chrono::high_resolution_clock::now();
    f();
    auto end = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
}

// ==============================
// MAIN
// ==============================
int main() {

    std::vector<float> A(N, 1.0f);
    std::vector<float> B(N, 2.0f);
    std::vector<float> C(N);

    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, N * sizeof(float));
    cudaMalloc(&d_B, N * sizeof(float));
    cudaMalloc(&d_C, N * sizeof(float));

    cudaMemcpy(d_A, A.data(), N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B.data(), N * sizeof(float), cudaMemcpyHostToDevice);

    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;

    std::cout << "\n===== VECTOR ADD PERFORMANCE =====\n";

    // CPU scalar
    double cpu_time = benchmark([&]() {
        vectorAddCPU(A.data(), B.data(), C.data());
    });
    std::cout << "CPU Scalar: " << cpu_time << " ms\n";

    // SSE
    double sse_time = benchmark([&]() {
        vectorAddSSE(A.data(), B.data(), C.data());
    });
    std::cout << "CPU SSE (128-bit): " << sse_time << " ms\n";

    // AVX
    double avx_time = benchmark([&]() {
        vectorAddAVX(A.data(), B.data(), C.data());
    });
    std::cout << "CPU AVX (256-bit): " << avx_time << " ms\n";

    // AVX-512
    double avx512_time = benchmark([&]() {
        vectorAddAVX512(A.data(), B.data(), C.data());
    });
    std::cout << "CPU AVX-512 (512-bit): " << avx512_time << " ms\n";

    // CUDA kernel
    double gpu_time = benchmark([&]() {
        vectorAddGPU<<<gridSize, blockSize>>>(d_A, d_B, d_C);
        cudaDeviceSynchronize();
    });
    std::cout << "CUDA Kernel: " << gpu_time << " ms\n";

    // THRUST
    thrust::device_vector<float> d_vecA(A.begin(), A.end());
    thrust::device_vector<float> d_vecB(B.begin(), B.end());
    thrust::device_vector<float> d_vecC(N);

    double thrust_time = benchmark([&]() {
        thrust::transform(d_vecA.begin(), d_vecA.end(),
                          d_vecB.begin(),
                          d_vecC.begin(),
                          AddFunctor());
        cudaDeviceSynchronize();
    });

    std::cout << "Thrust (High-Level CUDA): " << thrust_time << " ms\n";

    std::cout << "==================================\n";

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}