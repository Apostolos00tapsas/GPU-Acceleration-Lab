#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>

__global__ void matmul_naive_kernel(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

extern "C" float matmul_naive_gpu(const float* h_A, const float* h_B, float* h_C, int N) {
    auto t0 = std::chrono::high_resolution_clock::now();

    float *d_A, *d_B, *d_C;
    size_t size = N * N * sizeof(float);

    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);

    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((N + 15) / 16, (N + 15) / 16);

    matmul_naive_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();

    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);

    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

#ifdef STANDALONE_NAIVE_GPU_MATMUL
int main() {
    int N = 512;
    size_t size = N * N * sizeof(float);
    float *a = (float*)malloc(size), *b = (float*)malloc(size), *c = (float*)malloc(size);
    for(int i=0; i<N*N; i++) { a[i] = 1.0f; b[i] = 2.0f; }
    float ms = matmul_naive_gpu(a, b, c, N);
    printf("Naive GPU Time: %.2f ms\n", ms);
    free(a); free(b); free(c);
    return 0;
}
#endif