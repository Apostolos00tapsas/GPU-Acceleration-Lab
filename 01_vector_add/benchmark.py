#!/usr/bin/env python3
"""
benchmark.py — Build and run the vector addition benchmark,
then print a formatted table and optionally save a CSV.

Usage:
    python3 benchmark.py [--n 64000000] [--iters 5] [--save results.csv]
"""

import argparse
import subprocess
import sys
import os
import csv
from pathlib import Path

BUILD_DIR = Path(__file__).parent / "build"


def build():
    BUILD_DIR.mkdir(exist_ok=True)
    print("Building... ", end="", flush=True)
    r = subprocess.run(
        ["cmake", "..", "-DCMAKE_BUILD_TYPE=Release"],
        cwd=BUILD_DIR, capture_output=True, text=True
    )
    if r.returncode != 0:
        print("cmake FAILED:\n", r.stderr)
        sys.exit(1)
    r = subprocess.run(
        ["make", "-j", str(os.cpu_count())],
        cwd=BUILD_DIR, capture_output=True, text=True
    )
    if r.returncode != 0:
        print("make FAILED:\n", r.stderr)
        sys.exit(1)
    print("done.")


def run_benchmark(n: int, iters: int) -> str:
    exe = BUILD_DIR / "benchmark"
    if not exe.exists():
        build()
    r = subprocess.run([str(exe), str(n), str(iters)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print("Benchmark failed:\n", r.stderr)
        sys.exit(1)
    return r.stdout


def parse_output(output: str):
    rows = []
    for line in output.splitlines():
        parts = line.split()
        # Lines that contain a timing value (ends with ×)
        if parts and parts[-1].endswith("×"):
            # Label is everything before the numeric columns
            speedup = float(parts[-1].rstrip("×"))
            time_ms = float(parts[-3])
            bw_gbs  = float(parts[-2])
            label   = " ".join(parts[:-4])
            rows.append((label, time_ms, bw_gbs, speedup))
    return rows


def print_table(rows, n):
    print(f"\n{'='*65}")
    print(f"  Vector Addition Benchmark  |  N = {n:,} floats")
    print(f"{'='*65}")
    print(f"  {'Implementation':<26} {'Time (ms)':>10} {'BW (GB/s)':>10} {'Speedup':>8}")
    print(f"  {'-'*26} {'-'*10} {'-'*10} {'-'*8}")
    for label, ms, gbs, sx in rows:
        print(f"  {label:<26} {ms:>10.2f} {gbs:>10.1f} {sx:>7.1f}×")
    print(f"{'='*65}\n")


def save_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["implementation", "time_ms", "bandwidth_gbs", "speedup"])
        for row in rows:
            w.writerow(row)
    print(f"Results saved to {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n",     type=int, default=64_000_000)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--save",  type=str, default=None)
    args = parser.parse_args()

    if not (BUILD_DIR / "benchmark").exists():
        build()

    output = run_benchmark(args.n, args.iters)
    print(output)

    rows = parse_output(output)
    if rows:
        print_table(rows, args.n)
        if args.save:
            save_csv(rows, args.save)


if __name__ == "__main__":
    main()