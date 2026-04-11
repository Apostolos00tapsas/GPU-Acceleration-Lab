# Profiling — NVIDIA Nsight Compute

This directory contains profiling reports, methodology, and raw metrics
collected with **NVIDIA Nsight Compute (ncu)** for each kernel.

## Key metrics tracked

| Metric | Why it matters |
|--------|---------------|
| Achieved occupancy | Fraction of max warps active — low = underutilised SM |
| Memory throughput (GB/s) | Actual vs roofline peak bandwidth |
| L1/L2 cache hit rate | High miss rate → bottlenecked on global memory |
| Warp efficiency | Fraction of lanes active — divergence indicator |
| Compute throughput (TFLOP/s) | Actual vs peak — arithmetic vs memory bound |

## How to profile a kernel

```bash
# Profile the vector add CUDA kernel
ncu --set full \
    --export profiling/vec_add_report \
    ./01_vector_add/build/cuda_add 64000000

# Profile the naive matmul kernel
ncu --set full \
    --export profiling/matmul_naive_report \
    ./02_matrix_multiplication/build/matmul_naive 1024

# Profile the tiled matmul kernel
ncu --set full \
    --export profiling/matmul_tiled_report \
    ./02_matrix_multiplication/build/matmul_tiled 1024

# Open any report in the Nsight Compute GUI
ncu-ui profiling/matmul_tiled_report.ncu-rep
```

## Roofline analysis

Roofline model determines whether a kernel is **compute-bound** or
**memory-bound**:

```
Arithmetic intensity (AI) = FLOP / byte transferred

If AI < ridge_point  → memory-bound  (optimise memory access patterns)
If AI > ridge_point  → compute-bound (optimise instruction throughput)
```

| Kernel | AI (FLOP/byte) | Bound |
|--------|---------------|-------|
| Vector add (scalar) | 0.08 | Memory |
| Vector add (SIMD) | 0.08 | Memory |
| Vector add (CUDA) | 0.08 | Memory |
| Matmul naive | 0.25 | Memory (high global mem pressure) |
| Matmul tiled | 4.0+ | Approaching compute bound |

## Reports

Nsight Compute `.ncu-rep` files will be added here as experiments
progress. Screenshots of key metrics (occupancy, memory chart, roofline)
are included below.

> **Note:** `.ncu-rep` binary files are excluded from git tracking
> (see `.gitignore`). Regenerate locally with the commands above.
> PNG exports of key charts are committed here for reference.

## Quick CLI summary (no GUI)

```bash
# Print a concise summary to stdout (no file export)
ncu --metrics \
  sm__throughput.avg.pct_of_peak_sustained_elapsed,\
  l1tex__t_sector_hit_rate.pct,\
  lts__t_sector_hit_rate.pct,\
  sm__warps_active.avg.pct_of_peak_sustained_active \
  ./02_matrix_multiplication/build/matmul_tiled 1024
```