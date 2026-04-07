#include <iostream>
#include <vector>
#include <chrono>

#define N 1000000

// CPU version
void vectorAddCPU(const std::vector<float>& A,
                  const std::vector<float>& B,
                  std::vector<float>& C) {
    for (int i = 0; i < N; i++) {
        C[i] = A[i] + B[i];
    }
}

// GPU kernel
__global__ void vectorAddGPU(float* A, float* B, float* C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}

int main() {
    std::vector<float> A(N, 1.0f);
    std::vector<float> B(N, 2.0f);
    std::vector<float> C(N);

    // CPU timing
    auto start = std::chrono::high_resolution_clock::now();
    vectorAddCPU(A, B, C);
    auto end = std::chrono::high_resolution_clock::now();

    std::cout << "CPU Time: "
              << std::chrono::duration<double, std::milli>(end - start).count()
              << " ms\n";

    // Device memory
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, N * sizeof(float));
    cudaMalloc(&d_B, N * sizeof(float));
    cudaMalloc(&d_C, N * sizeof(float));

    cudaMemcpy(d_A, A.data(), N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B.data(), N * sizeof(float), cudaMemcpyHostToDevice);

    // GPU timing
    start = std::chrono::high_resolution_clock::now();

    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;

    vectorAddGPU<<<gridSize, blockSize>>>(d_A, d_B, d_C);

    cudaDeviceSynchronize();

    end = std::chrono::high_resolution_clock::now();

    std::cout << "GPU Time: "
              << std::chrono::duration<double, std::milli>(end - start).count()
              << " ms\n";

    cudaMemcpy(C.data(), d_C, N * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}