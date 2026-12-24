"""Figures from results/. Run: python analysis/plot_results.py"""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["small", "medium", "large"]


def save(fig, name):
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / name, dpi=200)
    plt.close(fig)


def grouped(ax, kernels, series):
    width = 0.8 / max(1, len(series))
    for i, (label, values) in enumerate(series.items()):
        ax.bar([x + i * width for x in range(len(kernels))], values, width, label=label)
    ax.set_xticks([x + 0.4 - width / 2 for x in range(len(kernels))], kernels, rotation=30, ha="right")
    ax.legend()


def main():
    rows = list(csv.DictReader(open(ROOT / "results/summary.csv", encoding="utf-8")))
    kernels = list(dict.fromkeys(r["kernel"] for r in rows))
    largest = max((r["size_name"] for r in rows), key=ORDER.index)
    big = [r for r in rows if r["size_name"] == largest]
    threads = sorted({int(r["threads"]) for r in big if r["method"] == "V3"})
    manifest = ROOT / "results/candidates.json"
    records = json.loads(manifest.read_text()) if manifest.is_file() else []

    if records:  # 1: correctness before and after repair
        fig, ax = plt.subplots(figsize=(7, 4))
        done = [k for k in kernels if any(r["kernel"] == k for r in records)]
        rate = lambda key: [mean(r[key] for r in records if r["kernel"] == k) * 100 for k in done]
        grouped(ax, done, {"first attempt (V4)": rate("v4_validated"), "after repair (V5)": rate("success")})
        ax.set_ylabel("validated (%)")
        save(fig, "correctness.png")

    # 2: runtime by method at the largest size (V2-V4 at max threads, V5 selected)
    fig, ax = plt.subplots(figsize=(8, 4))
    series = {}
    for method in ["V1", "V2", "V3", "V4", "V5"]:
        values = []
        for k in kernels:
            times = [float(r["median_s"]) for r in big
                     if r["kernel"] == k and r["method"] == method and r["median_s"]
                     and (method == "V1" or (r["config"] == "selected" if method == "V5"
                          else int(r["threads"]) == threads[-1]))]
            values.append(1000 * mean(times) if times else 0)
        series[method] = values
    grouped(ax, kernels, series)
    ax.set_yscale("log")
    ax.set_ylabel(f"median time (ms), {largest}")
    ax.set_title("Missing bar: no validated candidate")
    save(fig, "runtime_by_method.png")

    # 3: speedup against thread count
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), squeeze=False)
    for ax, k in zip(axes.flat, kernels):
        for method in ["V2", "V3", "V5"]:
            points = defaultdict(list)
            for r in big:
                if r["kernel"] == k and r["method"] == method and r["config"] == "fixed" and r["speedup"]:
                    points[int(r["threads"])].append(float(r["speedup"]))
            if points:
                ax.plot(sorted(points), [mean(points[p]) for p in sorted(points)], "o-", label=method)
        ax.axhline(1, color="gray", linestyle="--", linewidth=0.8)
        ax.set_title(k)
        ax.set_xticks(threads)
        ax.set_xlabel("threads")
        ax.set_ylabel("speedup")
        ax.legend()
    save(fig, "speedup_vs_threads.png")

    # 4: selected thread count by workload
    chosen = [r for r in rows if r["method"] == "V5" and r["config"] == "selected"]
    if chosen:
        fig, ax = plt.subplots(figsize=(8, 4))
        sizes = [s for s in ORDER if any(r["size_name"] == s for r in chosen)]
        series = {}
        for s in sizes:
            series[s] = []
            for k in kernels:
                v = [int(r["threads"]) for r in chosen if r["kernel"] == k and r["size_name"] == s]
                series[s].append(mean(v) if v else 0)
        grouped(ax, kernels, series)
        ax.set_ylabel("mean selected threads (1 = sequential)")
        save(fig, "selected_threads.png")


if __name__ == "__main__":
    main()
