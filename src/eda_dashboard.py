"""The four preparation plots used in the project."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_cleaning(stats, assets):
    names = ["Missing required fields", "Consecutive duplicates"]
    before = [stats["before"]["null_rows"], stats["before"]["duplicates"]]
    after = [stats["after"]["null_rows"], stats["after"]["duplicates"]]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.18, before, 0.36, label="Full raw")
    ax.bar(x + 0.18, after, 0.36, label="Clean retained sample")
    ax.set_xticks(x, names)
    ax.set_ylabel("Clicks")
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(assets) / "missing_duplicates_before_after.png")
    plt.close(fig)


def plot_sessions(clean, assets):
    lengths = clean.groupby("SessionID").size()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(lengths, bins=40, log=True)
    ax.set(xlabel="Clicks per session", ylabel="Sessions", title="Clean sample")
    fig.tight_layout()
    fig.savefig(Path(assets) / "session_length_distribution.png")
    plt.close(fig)


def plot_popularity(clean, assets):
    counts = clean["ItemID"].value_counts().to_numpy()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(np.arange(1, len(counts) + 1), counts)
    ax.set(xlabel="Item rank", ylabel="Clicks", title="Clean sample item popularity")
    fig.tight_layout()
    fig.savefig(Path(assets) / "item_frequency_long_tail.png")
    plt.close(fig)


def plot_time(train, assets):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(train["Time_Diff"], bins=50)
    axes[0].set_title("Train: seconds")
    axes[1].hist(train["Time_Diff_Scaled"], bins=50)
    axes[1].set_title("Train: log-scaled and standardized")
    fig.tight_layout()
    fig.savefig(Path(assets) / "time_diff_histograms.png")
    plt.close(fig)
