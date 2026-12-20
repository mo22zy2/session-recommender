"""Plot saved model evaluation results without running the models."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("1-2", "3-5", "6+")


def plot_metrics(results, assets):
    assets = Path(assets)
    assets.mkdir(parents=True, exist_ok=True)
    names = list(results)
    x = np.arange(len(GROUPS))
    width = 0.8 / len(names)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, metric in zip(axes, ("Recall@10", "MRR@10")):
        for i, name in enumerate(names):
            offset = (i - (len(names) - 1) / 2) * width
            ax.bar(x + offset, [results[name][group][metric] for group in GROUPS],
                   width, label=name)
        ax.set(title=metric, xlabel="Prefix length", xticks=x, xticklabels=GROUPS)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(7, len(names)))
    fig.suptitle("Test performance by prefix length")
    fig.tight_layout(rect=(0, 0.1, 1, 0.94))
    fig.savefig(assets / "performance_by_prefix_length.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    times = [results[name]["avg_ms"] for name in names]
    recall = [results[name]["Recall@10"] for name in names]
    ax.scatter(times, recall, s=55)
    if all(t > 0 for t in times):
        ax.set_xscale("log")
    for name, time, score in zip(names, times, recall):
        ax.annotate(name, (time, score), xytext=(6, 6), textcoords="offset points")
    ax.set(xlabel="Average prediction time (ms)", ylabel="Recall@10",
           title="Accuracy vs inference time")
    ax.margins(x=0.18, y=0.16)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(assets / "accuracy_vs_inference_time.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    results = json.loads((ROOT / "artifacts/metrics.json").read_text())
    plot_metrics(results, ROOT / "assets")
    print("Saved evaluation plots in assets/")
