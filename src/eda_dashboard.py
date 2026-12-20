"""Summaries and figures used by the preparation notebook."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def summarize(frame):
    lengths = frame.groupby("SessionID").size()
    popularity = frame["ItemID"].value_counts()
    timestamps = pd.to_datetime(frame["Timestamp"], utc=True, errors="coerce")
    categories = frame["Category"].astype("string").fillna("Missing").value_counts()
    return {
        "rows": len(frame),
        "sessions": int(len(lengths)),
        "items": int(frame["ItemID"].nunique()),
        "missing": {k: int(v) for k, v in frame.isna().sum().items()},
        "exact_duplicates": int(frame.duplicated().sum()),
        "lengths": {
            str(k): int(v)
            for k, v in lengths.clip(upper=20).value_counts().sort_index().items()
        },
        "popularity": [int(v) for v in popularity.head(500).values],
        "hour": [int((timestamps.dt.hour == h).sum()) for h in range(24)],
        "weekday": [int((timestamps.dt.dayofweek == d).sum()) for d in range(7)],
        "categories": {str(k): int(v) for k, v in categories.head(12).items()},
    }


def save_summary(path, summary):
    Path(path).write_text(json.dumps(summary, indent=2))


def plot_summaries(raw, clean, root):
    root = Path(root)
    assets = root / "assets"
    assets.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    for key, title in [
        ("lengths", "Session length (20 includes longer sessions)"),
        ("categories", "Most frequent categories"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        for ax, summary, label in zip(
            axes, [raw, clean], ["Full raw", "Clean retained sample"]
        ):
            values = summary[key]
            ax.bar(range(len(values)), list(values.values()), color="#5269b5")
            ax.set_xticks(range(len(values)), list(values), rotation=45)
            ax.set_title(label)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(assets / f"compare_{key}.png", dpi=130)
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for summary, label in [(raw, "Full raw"), (clean, "Clean retained sample")]:
        for ax, key in zip(axes.flat, ["hour", "weekday", "popularity", "missing"]):
            values = (
                list(summary[key].values())
                if isinstance(summary[key], dict)
                else summary[key]
            )
            total = sum(values) or 1
            ax.plot(range(len(values)), np.array(values) / total, label=label)
            ax.set_title(key.replace("_", " ").title())
    for ax in axes.flat:
        ax.legend()
    fig.tight_layout()
    fig.savefig(assets / "compare_activity.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(
        ["Retained", "Removed or sampled out"],
        [clean["rows"], raw["rows"] - clean["rows"]],
        color=["#28836e", "#b7c4df"],
    )
    ax.set_title("Clicks retained from full raw dataset")
    fig.tight_layout()
    fig.savefig(assets / "retained_clicks.png", dpi=130)
    plt.close(fig)


def plot_matched(matched, clean, root):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axes, ["lengths", "hour"]):
        for summary, label in [
            (matched, "Same sessions before"),
            (clean, "After cleaning"),
        ]:
            values = summary[key]
            counts = list(values.values()) if isinstance(values, dict) else values
            positions = (
                list(values) if isinstance(values, dict) else list(range(len(values)))
            )
            total = sum(counts) or 1
            ax.plot(positions, np.array(counts) / total * 100, marker=".", label=label)
        ax.set_title("Session lengths" if key == "lengths" else "Hourly clicks")
        ax.set_ylabel("Share (%)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(Path(root) / "assets/matched_sessions.png", dpi=130)
    plt.close(fig)


def plot_scaled(frame, root):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    for ax, column in zip(axes, ["Time_Diff", "Item_Popularity", "Session_Length"]):
        ax.hist(frame[column].dropna(), bins=40, color="#5269b5")
        ax.set_title(f"Standardized {column}")
    fig.tight_layout()
    fig.savefig(Path(root) / "assets/standardized_features.png", dpi=130)
    plt.close(fig)
