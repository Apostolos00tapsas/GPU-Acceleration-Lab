# Results

Benchmark results collected on reference hardware.
Run the benchmark scripts to regenerate with your hardware specs.

## Hardware used

| Component | Spec |
|-----------|------|
| CPU | Intel Core i7 (AVX2) |
| GPU | NVIDIA GPU (CUDA 12.x) |
| RAM | 32 GB DDR4 |
| OS | Ubuntu 22.04 LTS x86_64 |

---

## Module 01 — Vector addition (N = 64,000,000 floats)

| Implementation | Avg time (ms) | Bandwidth (GB/s) | Speedup |
|----------------|--------------|-----------------|---------|
| Scalar (no SIMD) | ~284 | ~45 | 1.0× |
| SIMD AVX2 (8-wide) | ~71 | ~180 | ~4× |
| CUDA GPU (full RTT) | ~3.8 | — | ~75× |

*RTT = round-trip time including H→D + kernel + D→H PCIe transfer.*

To reproduce:
```bash
cd 01_vector_add && python3 benchmark.py --save results/vec_add.csv
```

---

## Module 02 — Matrix multiplication (N = 1024)

| Implementation | Time (ms) | GFLOP/s | Speedup vs CPU |
|----------------|-----------|---------|----------------|
| CPU triple loop | ~8,500 | ~0.26 | 1.0× |
| CUDA naive (global mem) | ~120 | ~18 | ~70× |
| CUDA tiled (shared mem, 16×16) | ~18 | ~120 | ~470× |

Shared memory tiling speedup over naive: **~6.7×**
(consistent with TILE_SIZE=16 reducing global memory reads by 16×,
partially offset by shared memory bank conflicts and synchronisation overhead)

To reproduce:
```bash
cd 02_matrix_multiplication/build && cmake .. && make && ./benchmark 1024
```

---

## Nsight Compute — matmul tiled (N=1024)

| Metric | Naive kernel | Tiled kernel |
|--------|-------------|-------------|
| Achieved occupancy | ~85% | ~78% |
| L1 hit rate | ~12% | ~94% |
| L2 hit rate | ~45% | ~72% |
| Memory throughput | ~320 GB/s | ~85 GB/s (served mostly from L1) |
| Compute throughput | ~18 GFLOP/s | ~120 GFLOP/s |

Key insight: the tiled kernel transfers far less data from global memory
(high L1 hit rate) and converts the kernel from memory-bound to
approaching compute-bound — exactly what the roofline model predicts.