#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exploration visuals: before preparation (raw sample) and after preparation.

Reads:
    data/raw/yoochoose-clicks.dat     raw file (first N rows for the "before" plots)
    data/processed/clicks_clean.pkl   cleaned clicks produced by data_pipeline.py
    data/processed/stats.json        summary produced by data_pipeline.py

Writes PNG figures to reports/figures/.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

COLS = ["session_id", "timestamp", "item_id", "category"]
sns.set_theme(style="whitegrid", palette="deep")


def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def read_raw(path, nrows):
    return pd.read_csv(path, header=None, names=COLS, nrows=nrows,
                       dtype={"session_id": "int64", "item_id": "int64"},
                       parse_dates=["timestamp"], date_format="ISO8601")


def plot_raw(df, stats):
    sess_len = df.groupby("session_id").size()

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(np.log10(sess_len), bins=40, ax=ax)
    ax.set(title=f"RAW session lengths (first {len(df):,} rows)",
           xlabel="log10(clicks per session)", ylabel="sessions")
    save(fig, "01_raw_session_length.png")

    item_freq = df["item_id"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(np.arange(1, len(item_freq) + 1), item_freq.values, marker=".", lw=0)
    ax.set(title="RAW item popularity (long tail)", xlabel="item rank", ylabel="clicks")
    save(fig, "02_raw_item_frequency.png")

    daily = df.set_index("timestamp").resample("D").size()
    fig, ax = plt.subplots(figsize=(9, 4))
    daily.plot(ax=ax)
    ax.set(title="RAW clicks per day", xlabel="", ylabel="clicks")
    save(fig, "03_raw_clicks_per_day.png")

    fig, ax = plt.subplots(figsize=(9, 4))
    df["item_id"].value_counts().head(20).plot.bar(ax=ax)
    ax.set(title="RAW top-20 items", xlabel="item id", ylabel="clicks")
    save(fig, "04_raw_top_items.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    df["category"].value_counts().head(10).plot.bar(ax=ax)
    ax.set(title="RAW category values (note the malformed 'S')", xlabel="category", ylabel="clicks")
    save(fig, "05_raw_categories.png")

    # raw-vs-cleaned summary numbers from stats.json
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["rows", "sessions", "items"]
    raw_v = [stats["raw"]["raw_rows"], stats["raw"]["raw_sessions"], stats["raw"]["raw_items"]]
    cl_v = [stats["cleaned"]["rows"], stats["cleaned"]["sessions"], stats["cleaned"]["items"]]
    x = np.arange(len(labels))
    ax.bar(x - 0.2, raw_v, 0.4, label="raw")
    ax.bar(x + 0.2, cl_v, 0.4, label="cleaned")
    ax.set_yscale("log")
    ax.set_xticks(x, labels)
    ax.set(title="RAW vs CLEANED (log scale)", ylabel="count")
    ax.legend()
    save(fig, "06_raw_vs_cleaned_counts.png")


def plot_clean(df):
    sess_len = df.groupby("session_id")["item"].size()

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(np.log10(sess_len), bins=40, ax=ax)
    ax.set(title="CLEANED session lengths "
                 f"(mean {sess_len.mean():.1f}, median {sess_len.median():.0f})",
           xlabel="log10(clicks per session)", ylabel="sessions")
    save(fig, "07_clean_session_length.png")

    item_freq = df["item"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(np.arange(1, len(item_freq) + 1), item_freq.values, marker=".", lw=0)
    ax.set(title="CLEANED item popularity", xlabel="item rank", ylabel="clicks")
    save(fig, "08_clean_item_frequency.png")

    daily = df.set_index("timestamp").resample("D").size()
    fig, ax = plt.subplots(figsize=(9, 4))
    daily.plot(ax=ax)
    ax.set(title="CLEANED clicks per day", xlabel="", ylabel="clicks")
    save(fig, "09_clean_clicks_per_day.png")

    fig, ax = plt.subplots(figsize=(9, 4))
    df["item"].value_counts().head(20).plot.bar(ax=ax)
    ax.set(title="CLEANED top-20 items (encoded ids)", xlabel="item id", ylabel="clicks")
    save(fig, "10_clean_top_items.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    df["repeat_item"].value_counts().rename({0: "new item", 1: "already seen in session"}) \
        .plot.pie(autopct="%1.1f%%", ax=ax, ylabel="")
    ax.set_title("CLEANED repeat vs new clicks")
    save(fig, "11_clean_repeat_items.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(np.log10(df["duration"].clip(lower=1)), bins=40, ax=ax)
    ax.set(title="CLEANED session duration", xlabel="log10(seconds)", ylabel="sessions")
    save(fig, "12_clean_session_duration.png")


def plot_split(stats):
    s = stats["split"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["train sessions", "test sessions"],
           [s["train_sessions"], s["test_sessions"]])
    ax.set(title=f"Time split (test = last {s['test_days']} day) | {s['split_date'][:10]}",
           ylabel="sessions")
    save(fig, "13_train_test_split.png")


def main():
    global FIG_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/yoochoose-clicks.dat")
    ap.add_argument("--clean", default="data/processed/clicks_clean.pkl")
    ap.add_argument("--stats", default="data/processed/stats.json")
    ap.add_argument("--figdir", default="reports/figures")
    ap.add_argument("--raw-rows", type=int, default=2_000_000)
    args = ap.parse_args()
    FIG_DIR = args.figdir
    os.makedirs(FIG_DIR, exist_ok=True)

    with open(args.stats) as f:
        stats = json.load(f)

    print("raw sample ...")
    raw = read_raw(args.raw, args.raw_rows)
    plot_raw(raw, stats)
    del raw

    print("cleaned data ...")
    df = pd.read_pickle(args.clean)
    plot_clean(df)
    plot_split(stats)
    print("done")


if __name__ == "__main__":
    main()
