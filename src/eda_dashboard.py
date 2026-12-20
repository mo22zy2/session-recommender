"""Preparation plots used in the notebook and dashboard."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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


def plot_activity_heatmap(train, assets):
    """Count training clicks by UTC weekday and hour."""
    timestamps = pd.to_datetime(train["Timestamp"], utc=True).dropna()
    if timestamps.empty:
        raise ValueError("No training timestamps available for the heatmap.")
    counts = pd.crosstab(timestamps.dt.day_of_week, timestamps.dt.hour)
    counts = counts.reindex(index=range(7), columns=range(24), fill_value=0)
    dates = pd.date_range(timestamps.min().normalize(), timestamps.max().normalize(), freq="D")
    covered_days = set(dates.day_of_week)
    values = counts.to_numpy(dtype=float, copy=True)
    for day in range(7):
        if day not in covered_days:
            values[day, :] = np.nan

    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#e5e7eb")
    fig, ax = plt.subplots(figsize=(11, 4))
    image = ax.imshow(np.ma.masked_invalid(values), aspect="auto", cmap=cmap, vmin=0)
    ax.set_xticks(range(24))
    ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set(xlabel="Hour (UTC)", ylabel="Weekday (UTC)", title="Training click activity")
    fig.colorbar(image, ax=ax, label="Clicks")
    fig.tight_layout()
    assets = Path(assets)
    assets.mkdir(parents=True, exist_ok=True)
    fig.savefig(assets / "browsing_activity_heatmap.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    train = pd.read_parquet(root / "data/processed/train.parquet", columns=["Timestamp"])
    plot_activity_heatmap(train, root / "assets")
    print("Saved browsing activity heatmap in assets/")
