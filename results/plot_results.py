import pandas as pd
import matplotlib.pyplot as plt

# Load CSV
df = pd.read_csv("results/vector_add_results.csv")

# ==============================
# PLOT 1 — EXECUTION TIME
# ==============================
plt.figure()
plt.plot(df["N"], df["CPU_ms"], marker='o', label="CPU")
plt.plot(df["N"], df["GPU_ms"], marker='o', label="GPU")

plt.xlabel("Input Size (N)")
plt.ylabel("Execution Time (ms)")
plt.title("CPU vs GPU Execution Time")

plt.xscale("log")
plt.yscale("log")

plt.legend()
plt.grid()

plt.savefig("results/time_plot.png")
plt.show()

# ==============================
# PLOT 2 — SPEEDUP
# ==============================
plt.figure()
plt.plot(df["N"], df["Speedup"], marker='o')

plt.xlabel("Input Size (N)")
plt.ylabel("Speedup (CPU / GPU)")
plt.title("GPU Speedup Over CPU")

plt.xscale("log")

plt.grid()

plt.savefig("results/speedup_plot.png")
plt.show()