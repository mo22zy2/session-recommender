"""Split complete sessions by their final click timestamp."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def split_sessions(clicks):
    last_click = clicks.groupby("SessionID")["Timestamp"].max()
    test_start = last_click.max().normalize()
    val_start = test_start - pd.Timedelta(days=1)

    test_ids = last_click[last_click >= test_start].index
    val_ids = last_click[(last_click >= val_start) & (last_click < test_start)].index

    train = clicks[~clicks["SessionID"].isin(test_ids.union(val_ids))].copy()
    val = clicks[clicks["SessionID"].isin(val_ids)].copy()
    test = clicks[clicks["SessionID"].isin(test_ids)].copy()
    return train, val, test


def main():
    folder = ROOT / "data/processed"
    clicks = pd.read_parquet(folder / "clean.parquet")
    clicks["Timestamp"] = pd.to_datetime(clicks["Timestamp"], utc=True)
    for name, frame in zip(("train", "val", "test"), split_sessions(clicks)):
        frame.to_parquet(folder / f"{name}.parquet", index=False)
    print("Produced train, val and test splits")


if __name__ == "__main__":
    main()
