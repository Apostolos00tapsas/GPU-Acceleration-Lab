#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>

#define N 1000000

// ==============================
// CPU IMPLEMENTATION
// ==============================
void vectorAddCPU(const std::vector<float>& A,
                  const std::vector<float>& B,
                  std::vector<float>& C) {
    for (int i = 0; i < N; i++) {
        C[i] = A[i] + B[i];
    }
}

// ==============================
// GPU KERNEL
// ==============================
__global__ void vectorAddGPU(const float* A,
                             const float* B,
                             float* C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check to avoid out-of-range access
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}

// ==============================
// MAIN
// ==============================
int main() {

    // ------------------------------
    // Host data allocation
    // ------------------------------
    std::vector<float> A(N, 1.0f);
    std::vector<float> B(N, 2.0f);
    std::vector<float> C(N, 0.0f);
    std::vector<float> C_cpu(N, 0.0f);

    // ==============================
    // CPU EXECUTION + TIMING
    // ==============================
    auto cpu_start = std::chrono::high_resolution_clock::now();

    vectorAddCPU(A, B, C_cpu);

    auto cpu_end = std::chrono::high_resolution_clock::now();

    double cpu_time = std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count();

    std::cout << "CPU Time: " << cpu_time << " ms" << std::endl;

    // ==============================
    // DEVICE MEMORY ALLOCATION
    // ==============================
    float *d_A, *d_B, *d_C;

    cudaMalloc(&d_A, N * sizeof(float));
    cudaMalloc(&d_B, N * sizeof(float));
    cudaMalloc(&d_C, N * sizeof(float));

    // Copy data from host to device
    cudaMemcpy(d_A, A.data(), N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B.data(), N * sizeof(float), cudaMemcpyHostToDevice);

    // ==============================
    // GPU EXECUTION + PROPER TIMING
    // ==============================
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;

    cudaEventRecord(start);

    vectorAddGPU<<<gridSize, blockSize>>>(d_A, d_B, d_C);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float gpu_time = 0;
    cudaEventElapsedTime(&gpu_time, start, stop);

    std::cout << "GPU Kernel Time: " << gpu_time << " ms" << std::endl;

    // Copy result back to host
    cudaMemcpy(C.data(), d_C, N * sizeof(float), cudaMemcpyDeviceToHost);

    // Cleanup CUDA events
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    // ==============================
    // VALIDATION (CORRECTNESS CHECK)
    // ==============================
    bool valid = true;

    for (int i = 0; i < N; i++) {
        if (std::fabs(C[i] - C_cpu[i]) > 1e-5f) {
            valid = false;
            break;
        }
    }

    std::cout << "Validation: " << (valid ? "PASSED" : "FAILED") << std::endl;

    // ==============================
    // CLEANUP DEVICE MEMORY
    // ==============================
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}