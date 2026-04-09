#include <iostream>
#include <vector>
#include <chrono>
#include <fstream>
#include <cmath>
#include <ctime>
#include <cuda_runtime.h>

#define NUM_RUNS 5

// ==============================
// CUDA ERROR CHECK
// ==============================
#define CHECK_CUDA(call)                                             \
{                                                                    \
    cudaError_t err = call;                                          \
    if (err != cudaSuccess) {                                        \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err)       \
                  << " at line " << __LINE__ << std::endl;           \
        exit(EXIT_FAILURE);                                          \
    }                                                                \
}

// ==============================
// CPU IMPLEMENTATION
// ==============================
void vectorAddCPU(const std::vector<float>& A,
                  const std::vector<float>& B,
                  std::vector<float>& C,
                  int N) {
    for (int i = 0; i < N; i++) {
        C[i] = A[i] + B[i];
    }
}

// ==============================
// GPU KERNEL
// ==============================
__global__ void vectorAddGPU(const float* A,
                             const float* B,
                             float* C,
                             int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}

// ==============================
// GET TIMESTAMP STRING
// ==============================
std::string getTimestamp() {
    std::time_t now = std::time(nullptr);
    char buf[80];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", std::localtime(&now));
    return std::string(buf);
}

// ==============================
// GENERATE RUN ID (based on time)
// ==============================
int generateRunID() {
    return static_cast<int>(std::time(nullptr));
}

// ==============================
// MAIN
// ==============================
int main() {

    // ==============================
    // FILE SETUP
    // ==============================
    // std::ofstream file("results/vector_add_results.csv", std::ios::app);

    //if (!file.is_open()) {
    //    std::cerr << "Failed to open results file!" << std::endl;
    //    return -1;
    //}

    // Write header only if file is empty
    //file.seekp(0, std::ios::end);
    //if (file.tellp() == 0) {
    //    file << "run_id,timestamp,N,CPU_ms,GPU_ms,Speedup\n";
    //}

    int run_id = generateRunID();
    std::string timestamp = getTimestamp();

    std::cout << "Run ID: " << run_id << std::endl;
    std::cout << "Timestamp: " << timestamp << std::endl;

    // ==============================
    // BENCHMARK LOOP
    // ==============================
    for (int N = 10000; N <= 10000000; N *= 2) {

        //std::cout << "\nTesting N = " << N << std::endl;

        std::vector<float> A(N, 1.0f);
        std::vector<float> B(N, 2.0f);
        std::vector<float> C(N, 0.0f);
        std::vector<float> C_cpu(N, 0.0f);

        // ==============================
        // CPU TIMING
        // ==============================
        double cpu_total = 0;

        for (int run = 0; run < NUM_RUNS; run++) {
            auto start = std::chrono::high_resolution_clock::now();

            vectorAddCPU(A, B, C_cpu, N);

            auto end = std::chrono::high_resolution_clock::now();

            cpu_total += std::chrono::duration<double, std::milli>(end - start).count();
        }

        double cpu_time = cpu_total / NUM_RUNS;

        // ==============================
        // GPU MEMORY
        // ==============================
        float *d_A, *d_B, *d_C;

        CHECK_CUDA(cudaMalloc(&d_A, N * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_B, N * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_C, N * sizeof(float)));

        CHECK_CUDA(cudaMemcpy(d_A, A.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_B, B.data(), N * sizeof(float), cudaMemcpyHostToDevice));

        int blockSize = 256;
        int gridSize = (N + blockSize - 1) / blockSize;

        // ==============================
        // GPU TIMING
        // ==============================
        float gpu_total = 0;

        for (int run = 0; run < NUM_RUNS; run++) {

            cudaEvent_t start, stop;
            cudaEventCreate(&start);
            cudaEventCreate(&stop);

            cudaEventRecord(start);

            vectorAddGPU<<<gridSize, blockSize>>>(d_A, d_B, d_C, N);

            CHECK_CUDA(cudaGetLastError());

            cudaEventRecord(stop);
            cudaEventSynchronize(stop);

            float ms = 0;
            cudaEventElapsedTime(&ms, start, stop);

            gpu_total += ms;

            cudaEventDestroy(start);
            cudaEventDestroy(stop);
        }

        float gpu_time = gpu_total / NUM_RUNS;

        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaMemcpy(C.data(), d_C, N * sizeof(float), cudaMemcpyDeviceToHost));

        // ==============================
        // VALIDATION
        // ==============================
        bool valid = true;

        for (int i = 0; i < N; i++) {
            if (std::fabs(C[i] - C_cpu[i]) > 1e-5f) {
                valid = false;
                std::cerr << "Mismatch at index " << i
                          << " CPU: " << C_cpu[i]
                          << " GPU: " << C[i] << std::endl;
                break;
            }
        }

        if (!valid) {
            std::cerr << "Validation FAILED at N=" << N << std::endl;
            return -1;
        }

        // ==============================
        // SPEEDUP
        // ==============================
        double speedup = cpu_time / gpu_time;

        // ==============================
        // PRINT
        // ==============================
        // std::cout << "CPU: " << cpu_time << " ms | GPU: " << gpu_time << " ms | Speedup: " << speedup << "x\n";

        // ==============================
        // CSV LOGGING
        // ==============================
        //file << run_id << ","
        //     << timestamp << ","
        //     << N << ","
        //     << cpu_time << ","
        //     << gpu_time << ","
        //     << speedup << "\n";

        //file.flush();

        // Cleanup
        CHECK_CUDA(cudaFree(d_A));
        CHECK_CUDA(cudaFree(d_B));
        CHECK_CUDA(cudaFree(d_C));
    }

    //file.close();

    //std::cout << "\nResults saved to results/vector_add_results.csv\n";

    return 0;
}