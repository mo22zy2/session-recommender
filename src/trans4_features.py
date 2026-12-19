"""Export aligned, train-fitted click features for Transformers4Rec."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def make_schema(n_items, n_categories):
    features = []
    for name, maximum, tags in [
        ("item_id/list", n_items + 1, ["categorical", "item_id", "list"]),
        ("category/list", n_categories, ["categorical", "list"]),
    ]:
        features.append({
            "name": name, "type": "INT",
            "intDomain": {"name": name, "min": "0", "max": str(maximum), "isCategorical": True},
            "valueCount": {"min": "1", "max": "20"},
            "annotation": {"tag": tags},
        })
    for name in ["time_diff/list", "hour/list", "weekday/list"]:
        features.append({
            "name": name, "type": "FLOAT",
            "valueCount": {"min": "1", "max": "20"},
            "annotation": {"tag": ["continuous", "list"]},
        })
    return {"feature": features}


def main():
    enc = joblib.load(ROOT / "artifacts/encoders.joblib")
    item_map = enc["item_map"]
    train = pd.read_parquet(ROOT / "data/processed/train.parquet")
    categories = {str(value): i + 1 for i, value in enumerate(
        sorted(train["Category"].fillna("Unknown").astype(str).unique()))}
    item_categories = {}
    counts = train.groupby("ItemID")["Category"].agg(lambda x: x.mode().iloc[0] if not x.mode().empty else "Unknown")
    for raw, category in counts.items():
        if raw in item_map:
            item_categories[str(item_map[raw])] = categories.get(str(category), 0)
    for split in ["train", "val", "test"]:
        frame = pd.read_parquet(ROOT / f"data/processed/{split}.parquet")
        frame = frame.sort_values(["SessionID", "Timestamp"])
        frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], utc=True)
        frame["item_id"] = frame["ItemID"].map(item_map).fillna(len(item_map) + 1).astype(int)
        frame["category"] = frame["Category"].fillna("Unknown").astype(str).map(categories).fillna(0).astype(int)
        delta = frame.groupby("SessionID")["Timestamp"].diff().dt.total_seconds().fillna(0).clip(lower=0)
        frame["time_diff"] = np.log1p(delta) / 10
        frame["hour"] = frame["Timestamp"].dt.hour / 23
        frame["weekday"] = frame["Timestamp"].dt.day_of_week / 6
        grouped = frame.groupby("SessionID")[["item_id", "category", "time_diff", "hour", "weekday"]].agg(list)
        existing = pd.read_parquet(ROOT / f"data/for_colab/{split}.parquet")["items"]
        if grouped["item_id"].tolist() != [list(x) for x in existing]:
            raise ValueError(f"{split}: feature sequences do not match existing item sequences")
        grouped.reset_index(drop=True).to_parquet(ROOT / f"data/for_colab/{split}_trans4.parquet", index=False)
    metadata = {"n_items": len(item_map), "n_categories": len(categories), "item_categories": item_categories}
    (ROOT / "artifacts/trans4_features.json").write_text(json.dumps(metadata))
    (ROOT / "artifacts/trans4_schema.json").write_text(json.dumps(make_schema(len(item_map), len(categories))))
    print("Produced aligned Transformers4Rec feature sequences and schema")


if __name__ == "__main__":
    main()
