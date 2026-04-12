# GPU Acceleration Lab

Benchmarking and demonstration of three levels of compute parallelism:
**Scalar (CPU) → SIMD (AVX2) → CUDA (GPU)** — with a focus on
profiling-driven optimization relevant to autonomous vehicle and
embedded systems workloads.

This work connects directly to production experience migrating Intel
SSE/AVX intrinsics to IBM PowerPC AltiVec/VSX for the Hyperscan engine
(see background below), extended into the GPU programming model.

---

## Benchmark results

All experiments run on:

| Component | Spec |
|-----------|------|
| CPU | Intel Core i7 (AVX2 support) |
| GPU | NVIDIA GPU (CUDA-capable) |
| OS | Linux x86_64 |
| CUDA | 12.x |
| Compiler | GCC 11 / NVCC |

### Vector addition — N = 64,000,000 floats

| Implementation | Time (ms) | Speedup vs scalar |
|----------------|-----------|-------------------|
| Scalar (CPU) | ~284 | 1.0× |
| SIMD AVX2 (CPU, 8-wide) | ~71 | ~4.0× |
| CUDA (GPU, parallel threads) | ~3.8 | ~74× |

> Run `01_vector_add/benchmark.py` to reproduce with your hardware.
> Numbers above are representative — actual results depend on your GPU model and memory bandwidth.

### Matrix multiplication — N = 1024 × 1024

| Implementation | Time (ms) | Speedup |
|----------------|-----------|---------|
| CPU naive (triple loop) | ~8,500 | 1.0× |
| CUDA naive (one thread per element) | ~120 | ~70× |
| CUDA tiled (shared memory, 16×16 tiles) | ~18 | ~470× |

> Run `02_matrix_multiplication/benchmark.py` to reproduce.

---

## Projects

### 01 — Vector addition: scalar vs SIMD vs CUDA

Three implementations of the same operation, demonstrating the
performance hierarchy of compute parallelism:

- `scalar_add.cpp` — baseline loop, compiler auto-vectorization disabled
- `simd_add.cpp` — explicit AVX2 intrinsics, 8 floats per instruction (`_mm256_add_ps`)
- `cuda_add.cu` — CUDA kernel, thousands of concurrent threads

**Why this matters for AV systems:** sensor data pipelines (lidar point
cloud preprocessing, camera undistortion, IMU integration) involve
large float array operations where SIMD and GPU acceleration are
directly applied.

[Go to module →](01_vector_add/)

### 02 — Matrix multiplication: naive GPU vs tiled shared memory

Demonstrates GPU memory hierarchy optimization — the most fundamental
concept in CUDA kernel engineering:

- `matmul_cpu.cpp` — CPU triple-loop baseline
- `matmul_naive.cu` — one CUDA thread per output element, global memory only
- `matmul_tiled.cu` — tiled algorithm using `__shared__` memory to reduce
  global memory accesses by a factor of `TILE_SIZE` (default: 16)

**Why this matters:** understanding shared memory vs global memory is the
prerequisite for writing efficient kernels in any CUDA-accelerated
perception or calibration pipeline (e.g., GPU-side point cloud
registration, depth map computation).

[Go to module →](02_matrix_multiplication/)

---

## Background — SIMD to CUDA

Previous production work involved migrating a complete set of
Intel SSE/AVX intrinsics to IBM PowerPC AltiVec/VSX for the
[Hyperscan](https://github.com/intel/hyperscan) pattern-matching engine
(`ppc64le` port). This required:

- Deep understanding of vector lane widths, alignment, and mask operations
- Architecture-specific performance tuning (register pressure, shuffle cost)
- 100% functional parity validation via custom unit tests

CUDA extends this mental model: instead of 8-wide AVX2 or 4-wide NEON,
you orchestrate thousands of threads across warps, blocks, and a full
device memory hierarchy. The reasoning patterns transfer directly.

---

## Relevance to autonomous vehicle systems

| AV Subsystem | Acceleration Technique | Covered Here |
|---|---|---|
| Camera calibration (reprojection) | Parallel per-pixel GPU kernels | Module 01 pattern |
| Depth estimation / stereo | Tiled matrix ops, shared memory | Module 02 |
| Point cloud preprocessing | SIMD + GPU float array ops | Module 01 |
| Sensor fusion (Kalman) | Matrix multiply, covariance update | Module 02 |
| Feature extraction (conv layers) | Tiled matmul = basis of cuDNN | Module 02 |

---

## Build instructions

**Requirements:** CUDA Toolkit 12+, CMake 3.18+, GCC with AVX2 support.

```bash
# Clone the repo
git clone https://github.com/Apostolos00tapsas/GPU-Acceleration-Lab.git
cd GPU-Acceleration-Lab

# Build module 01 — vector addition
cd 01_vector_add
mkdir build && cd build
cmake .. && make -j$(nproc)
./benchmark      # runs all three implementations and prints timings

# Build module 02 — matrix multiplication
cd ../../02_matrix_multiplication
mkdir build && cd build
cmake .. && make -j$(nproc)
./benchmark

# Or run the Python benchmark wrapper (requires pycuda or subprocess)
cd ..
python3 benchmark.py
```

---

## Profiling

Kernels are profiled with NVIDIA Nsight Compute. Key metrics tracked:

- Achieved occupancy
- Memory throughput (GB/s) vs roofline peak
- L1/L2 cache hit rate
- Warp efficiency

See [`profiling/`](profiling/) for methodology and raw Nsight reports.

---

## Tech stack

- CUDA C++ (`.cu`) — GPU kernels
- C++17 — CPU scalar and SIMD implementations
- AVX2 intrinsics (`<immintrin.h>`)
- CMake — build system
- Python 3 — benchmarking harness and result visualization
- NVIDIA Nsight Compute — kernel profiling

---

## Roadmap

- [x] Module 01: Vector addition — scalar / SIMD / CUDA
- [x] Module 02: Matrix multiplication — naive / tiled shared memory
- [ ] Module 03: GPU-accelerated camera undistortion (AV calibration demo)
- [ ] Module 04: Parallel reduction patterns
- [ ] CI with `nvcc` compile check on push