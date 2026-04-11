# Module 02 — Matrix Multiplication: CPU vs CUDA Naive vs CUDA Tiled

Demonstrates the most important concept in CUDA kernel optimisation:
**GPU memory hierarchy** and the impact of shared memory on throughput.

## Files

| File | Description |
|------|-------------|
| `matmul_cpu.cpp` | Triple-loop CPU baseline, O(N³) |
| `matmul_naive.cu` | CUDA: one thread per element, global memory only |
| `matmul_tiled.cu` | CUDA: 16×16 tiles loaded into `__shared__` memory |
| `benchmark_main.cpp` | Unified benchmark comparing all three |
| `CMakeLists.txt` | Build configuration |

## Preconditions to Build & Run
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install build-essential cmake git -y
sudo apt install nvidia-cuda-toolkit -y
```
## Windows Users
In Case of Windows System
1. Open CMD or PowerShell
2. Type:
```bash
wsl --install
```
Ubuntu will be installed.
3. Restart PC.
4. Execute the bash code of Preconditions to Build & Run

## Build & run

```bash
mkdir build && cd build
cmake .. && make -j$(nproc)

./benchmark 1024        # N=1024 (default)
./benchmark 2048        # larger problem — CPU skipped automatically
```

## Why shared memory matters

In the naive kernel, every thread reads its entire row/column of A and B
from **global memory** (400–900 GB/s bandwidth, ~400 ns latency).
Many threads in the same block read the same data — wasteful.

In the tiled kernel, threads in the same block **collaborate** to load
a 16×16 tile of A and a 16×16 tile of B into `__shared__` memory
(bandwidth: ~16 TB/s, latency: ~5 ns), then reuse it for all 16
dot-product iterations.

```
Global memory reads (N=1024, TILE=16):
  Naive:  N³       = 1,073,741,824 reads
  Tiled:  N³/TILE  =    67,108,864 reads   → 16× reduction
```

## Connection to AV calibration workloads

Matrix multiplication is the computational core of:

- **Camera calibration** — solving the reprojection least-squares system
  (Jacobian^T × Jacobian → normal equations)
- **Sensor fusion** — Kalman filter covariance propagation
  (P = F P F^T + Q requires symmetric matrix multiply)
- **Deep learning inference** — every linear layer in a perception network
  is a batched GEMM

cuDNN's convolution kernels are implemented using exactly this tiling
strategy, extended to handle NHWC tensor layouts and mixed precision.