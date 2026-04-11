# Module 01 — Vector Addition: Scalar vs SIMD vs CUDA

Demonstrates the full parallelism hierarchy on a simple memory-bound
operation: element-wise addition of two float arrays of length N.

## Files

| File | Description |
|------|-------------|
| `scalar_add.cpp` | Baseline — single-threaded, no vectorisation |
| `simd_add.cpp` | AVX2 SIMD — 8 floats/instruction via `_mm256_add_ps` |
| `cuda_add.cu` | CUDA — one thread per element, event-timed |
| `benchmark_main.cpp` | Unified benchmark combining all three |
| `benchmark.py` | Python build + run + CSV export wrapper |
| `CMakeLists.txt` | CMake build file |

## Preconditions to Build & Run
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install build-essential cmake git -y
sudo apt install nvidia-cuda-toolkit -y
```
## Windows Users
In Case of Windows System
* 1. Open CMD or PowerShell
* 2. Type:
```bash
wsl --install
```
Ubuntu will be installed.
* 3. Restart PC.
* 4. Execute the bash code of Preconditions to Build & Run

## Build & run

```bash
cd 01_vector_add
mkdir build && cd build
cmake -S .. -B build -DCMAKE_CUDA_ARCHITECTURES=86
cmake .. && make -j$(nproc)

# Individual binaries
./scalar_add 64000000
./simd_add   64000000
./cuda_add   64000000

# Combined benchmark
./benchmark 64000000 5      # N=64M, 5 iterations

# Or via Python
cd ..
python3 benchmark.py --n 64000000 --iters 5 --save ../results/vec_add.csv
```

## Key concepts

**Scalar:** One float per CPU clock cycle. Compiler auto-vectorisation
disabled to isolate the baseline.

**SIMD AVX2:** `_mm256_add_ps` processes 256 bits = 8 × float32 per
instruction. On a 3 GHz core with IPC=4, theoretical peak ~96 GFLOP/s.

**CUDA:** The kernel launches `ceil(N/256)` blocks of 256 threads.
All N additions execute concurrently (up to SM occupancy limits).
Throughput is limited by global memory bandwidth (~500–900 GB/s on
modern NVIDIA GPUs), not compute.

## SIMD background

The AVX2 intrinsics pattern here mirrors the IBM AltiVec/VSX
equivalents used in a production SIMD migration:

| Operation | AVX2 (x86) | AltiVec/VSX (ppc64le) |
|-----------|-----------|----------------------|
| Load 8 floats | `_mm256_loadu_ps` | `vec_ld` / `vec_xl` |
| Add 8 floats | `_mm256_add_ps` | `vec_add` |
| Store 8 floats | `_mm256_storeu_ps` | `vec_st` / `vec_xst` |
| Width | 256-bit / 8 floats | 128-bit / 4 floats |

The GPU generalises this to thousands of concurrent lanes.