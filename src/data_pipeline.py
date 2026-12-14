#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Yoochoose data pipeline: raw audit -> cleaning -> preparation -> SR-SAN splits.

The raw file is intentionally left untouched; every transformation is recorded
in a cleaning report so the report/notebook can show "before vs after".

Outputs (all under data/processed/):
    clicks_clean.pkl        cleaned clicks (session_id, item, item_raw, timestamp)
    sessions_train.pkl      training sessions as item-id lists (for mining/app)
    sessions_test.pkl       test sessions (last day) as item-id lists
    train_1_64.txt          SR-SAN train split (1/64 of train sessions), pickle
    test.txt                SR-SAN test split (last day), pickle
    item_index.csv          encoded item id -> original item id + frequency
    cleaning_report.csv     per-stage row/session counts for the report
    stats.json              summary used by the app and the report

Usage:
    python src/data_pipeline.py                 # full run
    python src/data_pipeline.py --quick 2000000 # smoke test on first N rows
"""
import argparse
import json
import os
import pickle
import time

import numpy as np
import pandas as pd

RAW_PATH = os.path.join("data", "raw", "yoochoose-clicks.dat")
OUT_DIR = os.path.join("data", "processed")
COLS = ["session_id", "timestamp", "item_id", "category"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def snapshot(df, sessions=None):
    """Counts used in the cleaning report."""
    return {
        "rows": int(len(df)),
        "sessions": int(df["session_id"].nunique()) if sessions is None else int(sessions),
        "items": int(df["item_id"].nunique()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default=RAW_PATH)
    parser.add_argument("--out", default=OUT_DIR)
    parser.add_argument("--min-item-freq", type=int, default=5,
                        help="drop items seen fewer times (paper uses 5)")
    parser.add_argument("--test-days", type=int, default=1,
                        help="last N days become the test set (paper uses 1 for Yoochoose)")
    parser.add_argument("--train-frac", type=float, default=1 / 64,
                        help="fraction of train sessions kept for the DL split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", type=int, default=0,
                        help="only read the first N raw rows (smoke test, not a valid split)")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    report = []

    def add_stage(stage, before, after, note=""):
        report.append({
            "stage": stage,
            "rows_before": before["rows"], "rows_after": after["rows"],
            "rows_removed": before["rows"] - after["rows"],
            "sessions_before": before["sessions"], "sessions_after": after["sessions"],
            "items_before": before["items"], "items_after": after["items"],
            "note": note,
        })
        log(f"{stage:<28} rows {before['rows']:>10,} -> {after['rows']:>10,} "
            f"| sessions {before['sessions']:>9,} -> {after['sessions']:>9,} "
            f"| items {before['items']:>7,} -> {after['items']:>7,}  {note}")

    # ------------------------------------------------------------------ 1. load
    log(f"loading raw clicks from {args.raw}")
    read_kw = dict(header=None, names=COLS,
                   dtype={"session_id": "int64", "item_id": "int64", "category": "string"},
                   parse_dates=["timestamp"], date_format="ISO8601")
    if args.quick:
        raw = pd.read_csv(args.raw, nrows=args.quick, **read_kw)
    else:
        raw = pd.read_csv(args.raw, **read_kw)
    log(f"loaded {len(raw):,} rows")

    raw_stats = {
        "raw_rows": int(len(raw)),
        "raw_sessions": int(raw["session_id"].nunique()),
        "raw_items": int(raw["item_id"].nunique()),
        "raw_categories": int(raw["category"].nunique()),
        "date_min": str(raw["timestamp"].min()),
        "date_max": str(raw["timestamp"].max()),
        "null_rows": int(raw.isna().any(axis=1).sum()),
        "exact_dup_rows": int(raw.duplicated().sum()),
        "category_counts": {str(k): int(v) for k, v in
                            raw["category"].value_counts().head(20).items()},
    }
    log(f"raw audit: {raw_stats['null_rows']:,} rows with nulls, "
        f"{raw_stats['exact_dup_rows']:,} exact duplicates, "
        f"{raw_stats['date_min']} -> {raw_stats['date_max']}")

    df = raw.drop(columns=["category"])  # category only used for the audit
    del raw
    state = snapshot(df)

    # ------------------------------------------------- 2. drop nulls/invalid ts
    keep = df["session_id"].notna() & df["item_id"].notna() & df["timestamp"].notna()
    df = df.loc[keep]
    add_stage("drop nulls / invalid timestamps", state, snapshot(df))
    state = snapshot(df)

    # ------------------------------------------------------ 3. exact duplicates
    df = df.drop_duplicates(subset=["session_id", "timestamp", "item_id"])
    add_stage("drop exact duplicate clicks", state, snapshot(df))
    state = snapshot(df)

    # ------------------------------- 4. order by time, drop consecutive repeats
    df = df.sort_values(["session_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    prev_item = df.groupby("session_id", sort=False)["item_id"].shift()
    consec = prev_item.notna() & (prev_item == df["item_id"])
    df = df.loc[~consec].reset_index(drop=True)
    add_stage("drop consecutive repeat clicks", state, snapshot(df),
              "same item clicked twice in a row")
    state = snapshot(df)

    # ---------------------------------------------- 5. drop length-1 sessions
    lens = df.groupby("session_id")["item_id"].transform("size")
    df = df.loc[lens >= 2]
    add_stage("drop length-1 sessions", state, snapshot(df))
    state = snapshot(df)

    # ------------------------------------------------------- 6. rare items < 5
    item_freq = df["item_id"].value_counts()
    keep_items = set(item_freq[item_freq >= args.min_item_freq].index)
    df = df[df["item_id"].isin(keep_items)]
    add_stage(f"drop items seen < {args.min_item_freq} times", state, snapshot(df))
    state = snapshot(df)

    lens = df.groupby("session_id")["item_id"].transform("size")
    df = df.loc[lens >= 2]
    add_stage("re-drop sessions < 2 items", state, snapshot(df))
    state = snapshot(df)

    # ------------------------------------------------------------- 7. features
    log("engineering features")
    # dense encoding: most popular item -> 1 (0 is reserved for padding)
    freq_sorted = df["item_id"].value_counts().sort_index().sort_values(
        ascending=False, kind="mergesort")
    item_map = pd.Series(np.arange(1, len(freq_sorted) + 1), index=freq_sorted.index)
    df["item"] = df["item_id"].map(item_map).astype("int32")
    df = df.rename(columns={"item_id": "item_raw"})
    df["position"] = df.groupby("session_id").cumcount()
    df["time_gap"] = (df.groupby("session_id")["timestamp"].diff()
                      .dt.total_seconds().fillna(0))
    seen_before = df.duplicated(subset=["session_id", "item"])
    df["repeat_item"] = seen_before.astype("int8")
    sess_meta = df.groupby("session_id").agg(
        session_len=("item", "size"),
        session_start=("timestamp", "min"),
        session_end=("timestamp", "max"),
    )
    sess_meta["duration"] = (sess_meta["session_end"] - sess_meta["session_start"]).dt.total_seconds()
    df = df.merge(sess_meta, left_on="session_id", right_index=True, how="left")
    log(f"features: len positions, time_gap, repeat_item, session_len, duration")

    # --------------------------------------------------------------- 8. split
    log("splitting by time")
    max_date = df["timestamp"].max()
    # the paper uses a rolling window: splitdate = maxdate - 86400 * days
    split_date = max_date - pd.Timedelta(days=args.test_days)
    test_mask = df["session_end"] >= split_date
    train_df, test_df = df[~test_mask], df[test_mask]
    train_sessions = set(train_df["session_id"].unique())
    log(f"split date {split_date} | train sessions {len(train_sessions):,} "
        f"| test sessions {test_df['session_id'].nunique():,}")

    # items only in test are unknown to the model; keep them out of the DL test set
    known_items = set(train_df["item"].unique())
    test_known = test_df[test_df["item"].isin(known_items)]
    n_test_dropped = test_df["session_id"].nunique() - test_known["session_id"].nunique()
    log(f"test sessions with unknown items dropped: {n_test_dropped:,} sessions")

    # -------------------------------------------------------- 9. SR-SAN splits
    def expand(seqs):
        """All (prefix, next-item) pairs, mirroring the paper's process_seqs."""
        X, Y = [], []
        for seq in seqs:
            for i in range(1, len(seq)):
                X.append(list(seq[:-i]))
                Y.append(seq[-i])
        return X, Y

    train_seqs = train_df.groupby("session_id", sort=False)["item"].apply(list)
    test_seqs = test_known.groupby("session_id", sort=False)["item"].apply(list)

    n_keep = max(1, int(len(train_seqs) * args.train_frac))
    keep_ids = rng.choice(train_seqs.index.values, size=n_keep, replace=False)
    train_sub = train_seqs.loc[keep_ids]

    tr = expand(train_sub.tolist())
    te = expand(test_seqs.tolist())
    with open(os.path.join(args.out, "train_1_64.txt"), "wb") as f:
        pickle.dump(tr, f)
    with open(os.path.join(args.out, "test.txt"), "wb") as f:
        pickle.dump(te, f)
    log(f"SR-SAN split: train {n_keep:,} sessions -> {len(tr[0]):,} samples | "
        f"test {len(test_seqs):,} sessions -> {len(te[0]):,} samples")

    # ------------------------------------------------------- 10. save artifacts
    log("saving artifacts")
    df.to_pickle(os.path.join(args.out, "clicks_clean.pkl"))
    pd.DataFrame({"session_id": train_seqs.index, "items": train_seqs.values}).to_pickle(
        os.path.join(args.out, "sessions_train.pkl"))
    pd.DataFrame({"session_id": test_seqs.index, "items": test_seqs.values}).to_pickle(
        os.path.join(args.out, "sessions_test.pkl"))

    item_table = item_map.rename("item").rename_axis("item_raw").reset_index()
    item_table["freq"] = item_table["item_raw"].map(item_freq).fillna(0).astype(int)
    item_table.to_csv(os.path.join(args.out, "item_index.csv"), index=False)

    pd.DataFrame(report).to_csv(os.path.join(args.out, "cleaning_report.csv"), index=False)

    stats = {
        "dataset": "yoochoose-clicks",
        "raw": raw_stats,
        "cleaned": {
            "rows": int(len(df)),
            "sessions": int(df["session_id"].nunique()),
            "items": int(df["item"].nunique()),
            "avg_session_len": round(float(sess_meta["session_len"].mean()), 3),
            "median_session_len": float(sess_meta["session_len"].median()),
            "max_session_len": int(sess_meta["session_len"].max()),
            "repeat_rate": round(float(df["repeat_item"].mean()), 4),
        },
        "split": {
            "split_date": str(split_date), "test_days": args.test_days,
            "train_sessions": int(len(train_seqs)),
            "test_sessions": int(len(test_seqs)),
        },
        "dl_split": {
            "train_frac": args.train_frac, "train_sessions": int(n_keep),
            "train_samples": int(len(tr[0])), "test_samples": int(len(te[0])),
        },
        "params": {"min_item_freq": args.min_item_freq, "seed": args.seed,
                   "quick_rows": args.quick or None},
    }
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    log(f"done -> {args.out}")


if __name__ == "__main__":
    main()
