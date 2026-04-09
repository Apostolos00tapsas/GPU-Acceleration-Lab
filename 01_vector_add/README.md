# GPU Acceleration Lab - Vector Addition Profiling

This project implements a CUDA-based vector addition and analyzes its performance using **NVIDIA Nsight Systems**.

## 📊 Performance Analysis

The application was profiled to understand the interaction between the CPU (Host) and GPU (Device). The following insights were derived from the profiling reports.

### 1. CUDA API Statistics
The table below (from our profiling data) highlights that memory management is the primary bottleneck in simple CUDA kernels.

![CUDA API Statistics](https://github.com/Apostolos00tapsas/GPU-Acceleration-Lab/blob/main/profiling/vector_add_api_stats.png) 


* **cudaMalloc Overhead:** As shown in the report, `cudaMalloc` accounts for ~80% of the total API time. This is a one-time cost to initialize the GPU context and allocate global memory.
* **Memory vs. Compute:** `cudaMemcpy` takes significantly more time than the actual kernel execution, confirming that the application is **Memory Bound**.

### 2. Timeline Visualization
The Nsight Systems timeline provides a visual representation of the execution flow.

![Nsight Systems Timeline](https://github.com/Apostolos00tapsas/GPU-Acceleration-Lab/blob/main/profiling/vector_add_timeline_screenshot.png)

#### Key Observations:
* **Initial Latency:** The large red block at the start represents the first `cudaMalloc`. In CUDA, the first call to the API often incurs a heavy initialization penalty.
* **Kernel Execution:** The blue blocks represent the `vectorAddGPU` kernel. For small to medium $N$, the kernel execution time is almost negligible compared to data transfer.
* **Gaps (Idle Time):** The spaces between the "towers" indicate the time the GPU spends waiting for the CPU to log results and prepare the next iteration ($N$ scaling).

## 🚀 Conclusions
For simple element-wise operations like vector addition:
1. The **Data Transfer (PCIe)** is the bottleneck, not the GPU cores.
2. **Memory Allocation** should be minimized or handled outside of performance-critical loops.
3. Speedup becomes significant only when $N$ is large enough to amortize the cost of memory transfers.

## 🛠 How to Run Profiling
To generate the report via command line:
```powershell
nsys profile --stats=true -o profiling/vector_add_timeline --force-overwrite true 01_vector_add/vector_add_updated.exe