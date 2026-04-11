cmake_minimum_required(VERSION 3.18)

# Define nvcc path
if(NOT DEFINED CMAKE_CUDA_COMPILER)
    set(CMAKE_CUDA_COMPILER /usr/bin/nvcc)
endif()

project(matrix_multiplication LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

# --- TARGETS ---

# 1. CPU Baseline (Standalone)
add_executable(matmul_cpu matmul_cpu.cpp)
target_compile_definitions(matmul_cpu PRIVATE STANDALONE_CPU_MATMUL)
target_compile_options(matmul_cpu PRIVATE -O3 -march=native)

# 2. CUDA Naive (Standalone)
add_executable(matmul_naive matmul_naive.cu)
target_compile_definitions(matmul_naive PRIVATE STANDALONE_NAIVE_GPU_MATMUL)

# 3. CUDA Tiled (Standalone)
add_executable(matmul_tiled matmul_tiled.cu)
target_compile_definitions(matmul_tiled PRIVATE PRIVATE STANDALONE_TILED_GPU_MATMUL)

# 4. Combined Benchmark
# Εδώ ΔΕΝ ορίζουμε το STANDALONE, ώστε να αγνοηθούν οι main() στα .cu αρχεία
add_executable(benchmark
    benchmark_main.cpp
    matmul_cpu.cpp
    matmul_naive.cu
    matmul_tiled.cu
)

target_compile_options(benchmark PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native>
)

set_target_properties(benchmark PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)