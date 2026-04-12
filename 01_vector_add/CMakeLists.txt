cmake_minimum_required(VERSION 3.18)

# Define nvcc pathe 
if(NOT DEFINED CMAKE_CUDA_COMPILER)
    set(CMAKE_CUDA_COMPILER /usr/bin/nvcc)
endif()

project(vector_add LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# Detect GPU architecture — override with: cmake -DCMAKE_CUDA_ARCHITECTURES=86
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86)   # Turing default; adjust for your GPU
endif()

# ---- Scalar baseline ----
add_executable(scalar_add scalar_add.cpp)
target_compile_definitions(scalar_add PRIVATE STANDALONE_SCALAR)
target_compile_options(scalar_add PRIVATE -O2 -fno-tree-vectorize)

# ---- SIMD AVX2 ----
add_executable(simd_add simd_add.cpp)
target_compile_definitions(simd_add PRIVATE STANDALONE_SIMD)
target_compile_options(simd_add PRIVATE -O2 -mavx2)

# ---- CUDA GPU ----
add_executable(cuda_add cuda_add.cu)
target_compile_definitions(cuda_add PRIVATE STANDALONE_CUDA)
set_target_properties(cuda_add PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON)

# ---- Combined benchmark binary ----
add_executable(benchmark
  benchmark_main.cpp
  scalar_add.cpp
  simd_add.cpp
  cuda_add.cu)
target_compile_options(benchmark PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O2 -mavx2>)
set_target_properties(benchmark PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON)