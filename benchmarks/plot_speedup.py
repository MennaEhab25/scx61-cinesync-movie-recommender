"""Aggregate raw benchmark timings (median of 3 runs) and plot docs/speedup.png."""

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    csv_path = Path("benchmarks/results.csv")
    by_workers = defaultdict(list)

    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_workers[int(row["workers"])].append(float(row["elapsed_sec"]))

    workers_sorted = sorted(by_workers.keys())
    medians = {w: statistics.median(by_workers[w]) for w in workers_sorted}
    t1 = medians[workers_sorted[0]]

    print("\n| Workers | Median Time (s) | Speedup | Efficiency |")
    print("|---:|---:|---:|---:|")
    speedups = []
    for w in workers_sorted:
        med = medians[w]
        sp = t1 / med
        eff = sp / w
        speedups.append(sp)
        print(f"| {w} | {med:.3f} | {sp:.2f}x | {eff * 100:.1f}% |")

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    ax.plot(workers_sorted, speedups, marker="o", linewidth=2.2, color="#2563eb", label="Measured Speedup (Spark ALS)")
    ax.plot(workers_sorted, workers_sorted, linestyle="--", linewidth=1.6, color="#6b7280", label="Ideal Linear Speedup")
    for w, sp in zip(workers_sorted, speedups):
        ax.annotate(f"{sp:.2f}x", (w, sp), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)

    ax.set_title("CineSync Spark ALS — Speedup vs. Workers (MovieLens 1M)")
    ax.set_xlabel("Number of Spark Workers")
    ax.set_ylabel("Speedup = T(1) / T(N)")
    ax.set_xticks(workers_sorted)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    plt.tight_layout()

    out_png = Path("docs/speedup.png")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    print(f"Saved chart to {out_png}")


if __name__ == "__main__":
    main()
