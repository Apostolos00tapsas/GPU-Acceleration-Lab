#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>

#define TILE_WIDTH 16

__global__ void matmul_tiled_kernel(const float* A, const float* B, float* C, int N) {
    __shared__ float s_A[TILE_WIDTH][TILE_WIDTH];
    __shared__ float s_B[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x; int by = blockIdx.y;
    int tx = threadIdx.x; int ty = threadIdx.y;

    int row = by * TILE_WIDTH + ty;
    int col = bx * TILE_WIDTH + tx;
    float sum = 0.0f;

    // Μετακινούμε τα tiles κατά μήκος του πίνακα
    for (int m = 0; m < (N + TILE_WIDTH - 1) / TILE_WIDTH; ++m) {
        // Φόρτωση του Tile από την Global στη Shared Memory
        if (row < N && (m * TILE_WIDTH + tx) < N)
            s_A[ty][tx] = A[row * N + (m * TILE_WIDTH + tx)];
        else
            s_A[ty][tx] = 0.0f;

        if (col < N && (m * TILE_WIDTH + ty) < N)
            s_B[ty][tx] = B[(m * TILE_WIDTH + ty) * N + col];
        else
            s_B[ty][tx] = 0.0f;

        __syncthreads(); // Αναμονή μέχρι να φορτώσουν όλα τα threads το tile

        for (int k = 0; k < TILE_WIDTH; ++k)
            sum += s_A[ty][k] * s_B[k][tx];

        __syncthreads(); // Αναμονή πριν φορτώσουμε το επόμενο tile
    }

    if (row < N && col < N)
        C[row * N + col] = sum;
}

extern "C" float matmul_tiled_gpu(const float* h_A, const float* h_B, float* h_C, int N) {
    auto t0 = std::chrono::high_resolution_clock::now();

    float *d_A, *d_B, *d_C;
    size_t size = N * N * sizeof(float);

    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);

    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(TILE_WIDTH, TILE_WIDTH);
    dim3 blocksPerGrid((N + TILE_WIDTH - 1) / TILE_WIDTH, (N + TILE_WIDTH - 1) / TILE_WIDTH);

    matmul_tiled_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();

    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);

    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

#ifdef STANDALONE_TILED_GPU_MATMUL
int main() {
    int N = 512;
    size_t size = N * N * sizeof(float);
    float *a = (float*)malloc(size), *b = (float*)malloc(size), *c = (float*)malloc(size);
    for(int i=0; i<N*N; i++) { a[i] = 1.0f; b[i] = 2.0f; }
    float ms = matmul_tiled_gpu(a, b, c, N);
    printf("Tiled GPU Time: %.2f ms\n", ms);
    free(a); free(b); free(c);
    return 0;
}
#endif