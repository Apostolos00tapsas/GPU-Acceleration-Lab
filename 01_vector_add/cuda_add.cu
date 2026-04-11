#include <iostream>
#include <vector>
#include <chrono>

#include <cuda_runtime.h>
#include <chrono>

// Kernel runs on GPU 
__global__ void vector_add_kernel(const float* A, const float* B, float* C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}

// The function called by main (this is where "extern "C" is used and it returns a float)
extern "C" float vector_add_cuda(const float* host_A, const float* host_B, float* host_C, int N) {
    auto t0 = std::chrono::high_resolution_clock::now();

    //GPU (Device pointers)
    size_t bytes = N * sizeof(float);
    float *dev_A, *dev_B, *dev_C;
    cudaMalloc(&dev_A, bytes);
    cudaMalloc(&dev_B, bytes);
    cudaMalloc(&dev_C, bytes);

    //Copy CPU (Host) -> GPU (Device)
    cudaMemcpy(dev_A, host_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dev_B, host_B, bytes, cudaMemcpyHostToDevice);

    // 4. Define Block & Grid and Close Kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    vector_add_kernel<<<blocksPerGrid, threadsPerBlock>>>(dev_A, dev_B, dev_C, N);

    // Copy Result GPU (Device) -> CPU (Host)
    cudaMemcpy(host_C, dev_C, bytes, cudaMemcpyDeviceToHost);

    auto t1 = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Free GPU Memory
    cudaFree(dev_A);
    cudaFree(dev_B);
    cudaFree(dev_C);

    // Return time 
    return static_cast<float>(elapsed_ms);
}

#ifdef STANDALONE_CUDA
int main() {
    int N = 1000000;
    std::vector<float> A(N, 1.0f);
    std::vector<float> B(N, 2.0f);
    std::vector<float> C(N);

    // Device memory
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, N * sizeof(float));
    cudaMalloc(&d_B, N * sizeof(float));
    cudaMalloc(&d_C, N * sizeof(float));

    cudaMemcpy(d_A, A.data(), N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B.data(), N * sizeof(float), cudaMemcpyHostToDevice);

    // GPU timing
    auto start = std::chrono::high_resolution_clock::now();

    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;

    // Call kernel 
    vector_add_kernel<<<gridSize, blockSize>>>(d_A, d_B, d_C, N);

    cudaDeviceSynchronize();

    auto end = std::chrono::high_resolution_clock::now();

    std::cout << "GPU Time: "
              << std::chrono::duration<double, std::milli>(end - start).count()
              << " ms\n";

    cudaMemcpy(C.data(), d_C, N * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}
#endif