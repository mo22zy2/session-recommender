"""Block A - Cleaning + raw EDA.

Reads the raw YooChoose clicks file (dirty on purpose), records "before" stats and
plots, cleans it in the SRS order, keeps the most recent 1/64 of sessions and saves
the result as parquet plus "after" stats and plots.

Run from the repo root:  python -m src.clean
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed; plots are saved as PNG
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CLICKS = ROOT / "data" / "raw" / "yoochoose-clicks.dat"
RAW_BUYS = ROOT / "data" / "raw" / "yoochoose-buys.dat"
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
PLOTS = ROOT / "outputs" / "plots"

MIN_SESSION_LEN = 2  # need at least 2 clicks to have a "next item"
SLICE_DIVISOR = 64  # most recent 1/64 of sessions (SRS locked decision)
SEED = 42

COLUMNS = ["session_id", "timestamp", "item_id", "category"]


# --------------------------------------------------------------------------- io
def load_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        header=None,
        names=COLUMNS,
        dtype={"session_id": "int64", "item_id": "int64", "category": "str"},
        parse_dates=["timestamp"],
    )
    return df.sort_values(["session_id", "timestamp"]).reset_index(drop=True)


def _jsonable(value):
    """Convert numpy / pandas / datetime values so json.dump works."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else round(float(value), 6)
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(value)
    return value


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(_jsonable(obj), fh, indent=2)


# ---------------------------------------------------------------------- summary
def summarize(df: pd.DataFrame, label: str) -> dict:
    """Stats recorded identically before and after cleaning so they compare 1:1."""
    sess_len = df.groupby("session_id").size()
    item_freq = df["item_id"].value_counts()
    describe = sess_len.describe(percentiles=[0.5, 0.75, 0.9, 0.99])

    stats = {
        "label": label,
        "rows": int(len(df)),
        "sessions": int(df["session_id"].nunique()),
        "items": int(df["item_id"].nunique()),
        "timestamp_min": df["timestamp"].min(),
        "timestamp_max": df["timestamp"].max(),
        "nulls_per_column": df[COLUMNS].isna().sum().to_dict(),
        "exact_duplicate_rows": int(df.duplicated(subset=COLUMNS[:3]).sum()),
        "session_length": {
            "mean": describe.get("mean"),
            "std": describe.get("std"),
            "min": describe.get("min"),
            "median": describe.get("50%"),
            "p75": describe.get("75%"),
            "p90": describe.get("90%"),
            "p99": describe.get("99%"),
            "max": describe.get("max"),
        },
        "pct_sessions_length_1": float((sess_len == 1).mean()),
        "item_freq_mean": float(item_freq.mean()),
        "item_freq_median": float(item_freq.median()),
        "category_nunique": int(df["category"].nunique()),
        "top_categories": df["category"].value_counts().head(15).to_dict(),
    }
    print(f"--- {label} ---")
    print(f"rows: {stats['rows']:,}  sessions: {stats['sessions']:,}  items: {stats['items']:,}")
    print(f"range: {stats['timestamp_min']} -> {stats['timestamp_max']}")
    print(f"nulls: {stats['nulls_per_column']}  exact dups: {stats['exact_duplicate_rows']:,}")
    print(f"session len: mean {describe['mean']:.2f} median {describe['50%']:.0f} "
          f"p99 {describe['99%']:.0f} max {describe['max']:.0f}")
    print(f"categories: {stats['category_nunique']}")
    return stats


# ------------------------------------------------------------------------ plots
def plot_overview(df: pd.DataFrame, label: str, out_path: Path) -> None:
    sess_len = df.groupby("session_id").size()
    item_freq = df["item_id"].value_counts()

    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(label)

    ax[0, 0].hist(sess_len.clip(upper=30), bins=30)
    ax[0, 0].set_yscale("log")
    ax[0, 0].set_title("Session length (capped at 30, log y)")
    ax[0, 0].set_xlabel("clicks per session")

    top = item_freq.head(20)
    ax[0, 1].barh(top.index.astype(str)[::-1], top.values[::-1])
    ax[0, 1].set_title("Top 20 most clicked items")

    ax[1, 0].loglog(np.arange(1, len(item_freq) + 1), item_freq.values)
    ax[1, 0].set_title("Item popularity (rank vs clicks, log-log)")
    ax[1, 0].set_xlabel("item rank")
    ax[1, 0].set_ylabel("clicks")

    daily = df.set_index("timestamp").resample("D").size()
    ax[1, 1].plot(daily.index, daily.values)
    ax[1, 1].tick_params(axis="x", rotation=30)
    ax[1, 1].set_title("Clicks per day")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_missing_dups(stats: dict, out_path: Path) -> None:
    """Evidence that the raw data is dirty: nulls per column + exact duplicate rows."""
    nulls = stats["nulls_per_column"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].barh(list(nulls.keys()), list(nulls.values()))
    ax[0].set_title("Nulls per column (raw data)")
    ax[0].set_xlabel("rows with null")

    ax[1].bar(["exact duplicate rows"], [stats["exact_duplicate_rows"]])
    ax[1].set_title("Exact duplicates (same session, timestamp, item)")
    ax[1].set_ylabel("rows")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_categories(df: pd.DataFrame, out_path: Path) -> None:
    counts = df["category"].value_counts().head(15)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(counts.index.astype(str)[::-1], counts.values[::-1])
    ax.set_xscale("log")
    ax.set_title("Top 15 categories (log x)")
    ax.set_xlabel("clicks")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_buys(buys: pd.DataFrame, out_path: Path) -> None:
    """The one optional buys plot allowed by the SRS."""
    fig, ax = plt.subplots(1, 2, figsize=(14, 4))
    daily = buys.set_index("timestamp").resample("D").size()
    ax[0].plot(daily.index, daily.values)
    ax[0].set_title("Purchase events per day")
    ax[0].tick_params(axis="x", rotation=30)

    top = buys["item_id"].value_counts().head(20)
    ax[1].barh(top.index.astype(str)[::-1], top.values[::-1])
    ax[1].set_title("Top 20 purchased items")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------- cleaning
def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    """Clean in the exact SRS order and keep the most recent 1/64 of sessions."""
    steps: dict[str, dict] = {}

    def record(name: str, before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
        steps[name] = {
            "rows_before": int(len(before)),
            "rows_after": int(len(after)),
            "rows_removed": int(len(before) - len(after)),
        }
        print(f"{name}: {steps[name]['rows_removed']:,} rows removed "
              f"({steps[name]['rows_removed'] / max(len(before), 1):.1%})")
        return after

    # 1. drop rows with null session_id / timestamp / item_id
    after = df.dropna(subset=["session_id", "timestamp", "item_id"])
    df = record("drop_null_keys", df, after)

    # 2. fill null categories
    n_null_cat = int(df["category"].isna().sum())
    df = df.assign(category=df["category"].fillna("Unknown"))
    steps["fill_null_category"] = {"rows_filled": n_null_cat}
    print(f"fill_null_category: {n_null_cat:,} rows filled with 'Unknown'")

    # 3. exact duplicates (same session, timestamp, item)
    after = df.drop_duplicates(subset=["session_id", "timestamp", "item_id"])
    df = record("drop_exact_duplicates", df, after)

    # 4. keep click order inside each session
    df = df.sort_values(["session_id", "timestamp"]).reset_index(drop=True)

    # 5. consecutive repeats of the same item inside a session
    same_as_prev = df.groupby("session_id")["item_id"].shift() == df["item_id"]
    after = df[~same_as_prev].reset_index(drop=True)
    df = record("drop_consecutive_repeats", df, after)

    # 6. sessions too short to have a "next item"
    sess_counts = df.groupby("session_id").size()
    keep = sess_counts[sess_counts >= MIN_SESSION_LEN].index
    after = df[df["session_id"].isin(keep)].reset_index(drop=True)
    df = record("drop_short_sessions", df, after)

    # 7. most recent 1/64 of sessions by last activity
    last_ts = df.groupby("session_id")["timestamp"].max()
    n_keep = int(np.ceil(len(last_ts) / SLICE_DIVISOR))
    kept_sessions = last_ts.sort_values(ascending=False, kind="mergesort").head(n_keep).index
    after = df[df["session_id"].isin(kept_sessions)].reset_index(drop=True)
    slice_info = {
        "sessions_before": int(len(last_ts)),
        "sessions_kept": int(n_keep),
        "sessions_dropped": int(len(last_ts) - n_keep),
        "cutoff_timestamp": last_ts.loc[kept_sessions].min(),
        "rows_before": int(len(df)),
        "rows_after": int(len(after)),
    }
    print(f"slice_1_64: kept {n_keep:,} sessions "
          f"(cutoff {slice_info['cutoff_timestamp']}), rows {len(df):,} -> {len(after):,}")
    df = after

    return df, steps, slice_info


# ----------------------------------------------------------------------- checks
def gate_checks(clean_df: pd.DataFrame, pre_slice_rows: int, slice_info: dict) -> None:
    assert not clean_df[["session_id", "timestamp", "item_id", "category"]].isna().any().any(), \
        "nulls left in key columns"
    same_as_prev = (
        clean_df.groupby("session_id")["item_id"].shift() == clean_df["item_id"]
    )
    assert not same_as_prev.any(), "consecutive duplicates left"
    lengths = clean_df.groupby("session_id").size()
    assert lengths.min() >= MIN_SESSION_LEN, "session shorter than 2 left"
    assert (clean_df.groupby("session_id")["timestamp"].diff().dropna()
            >= pd.Timedelta(0)).all(), "timestamps not sorted inside sessions"
    assert slice_info["sessions_kept"] == int(np.ceil(slice_info["sessions_before"] / SLICE_DIVISOR)), \
        "slice did not keep exactly ceil(n/64) sessions"
    assert clean_df["session_id"].nunique() == slice_info["sessions_kept"], \
        "sessions lost during slicing (whole sessions must be kept)"
    row_ratio = len(clean_df) / max(pre_slice_rows, 1)
    expected = 1 / SLICE_DIVISOR
    print(f"row ratio after slice: {row_ratio:.5f} vs expected ~{expected:.5f}")
    if abs(row_ratio - expected) > 0.05 * expected:
        print("WARNING: row ratio deviates >5% from 1/64 (session lengths vary; "
              "session count is the exact check)")
    assert 0.5 * expected < row_ratio < 2 * expected, "slice row ratio out of sanity band"
    print(f"span in days: {(clean_df['timestamp'].max() - clean_df['timestamp'].min()).days}")


# ------------------------------------------------------------------------- main
def main() -> None:
    np.random.seed(SEED)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)

    print(f"loading {RAW_CLICKS} ...")
    raw = load_raw(RAW_CLICKS)

    # before stats + raw EDA plots
    stats_before = summarize(raw, "RAW")
    save_json(stats_before, ARTIFACTS / "stats_before.json")
    plot_overview(raw, "RAW data", PLOTS / "raw_overview.png")
    plot_missing_dups(stats_before, PLOTS / "raw_missing_dups.png")
    plot_categories(raw, PLOTS / "raw_category_distribution.png")
    del raw

    print("\ncleaning ...")
    cleaned, steps, slice_info = clean(load_raw(RAW_CLICKS))
    pre_slice_rows = steps["drop_short_sessions"]["rows_after"]

    cleaned.to_parquet(PROCESSED / "cleaned.parquet", index=False)
    print(f"saved {PROCESSED / 'cleaned.parquet'} ({len(cleaned):,} rows)")

    # after stats + plots (same functions as raw so they compare 1:1)
    stats_after = summarize(cleaned, "CLEANED")
    stats_after["cleaning_steps"] = steps
    stats_after["slice_info"] = slice_info
    save_json(stats_after, ARTIFACTS / "stats_after_clean.json")
    plot_overview(cleaned, "CLEANED data", PLOTS / "cleaned_overview.png")

    # the one optional buys plot
    try:
        buys = pd.read_csv(
            RAW_BUYS,
            header=None,
            names=["session_id", "timestamp", "item_id", "price", "quantity"],
            dtype={"session_id": "int64", "item_id": "int64"},
            parse_dates=["timestamp"],
        )
        plot_buys(buys, PLOTS / "buys_overview.png")
        print(f"buys: {len(buys):,} purchase events plotted")
    except FileNotFoundError:
        print("buys file missing - skipping the optional buys plot")

    gate_checks(cleaned, pre_slice_rows, slice_info)
    print("\nGate A passed.")


if __name__ == "__main__":
    main()
