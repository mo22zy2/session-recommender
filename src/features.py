"""Block B - Time split + feature engineering + train-only encoders.

Reads the cleaned 1/64 slice, splits it with 24h time windows, fits every
encoder/scaler on TRAIN ONLY (leakage rule), and writes:
    data/processed/{train,val,test}.parquet     prepared tables
    data/processed/sessions_{split}.pkl         encoded session lists (Colab inputs)
    artifacts/encoders.json                    item map, category map, scaler params
    artifacts/popularity.npy                   train click counts by encoded id
    artifacts/stats_after_prep.json            per-split stats + UNK rates
    outputs/plots/{time_diff_log1p,hour_weekday_heatmap[,transition_top30]}.png

Run from the repo root:  python -m src.features
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CLEANED = ROOT / "data" / "processed" / "cleaned.parquet"
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
PLOTS = ROOT / "outputs" / "plots"

SEED = 42
MIN_ITEM_CLICKS = 5  # train-only vocabulary threshold
MIN_TEST_SESSIONS = 5_000  # abort below this: metrics would be meaningless
WINDOW = pd.Timedelta(hours=24)

SCALED_FEATURES = ["Time_Diff", "Item_Popularity", "Session_Length"]
FEATURE_COLUMNS = [
    "item_idx",
    "Time_Diff",
    "Hour_of_Day",
    "Day_of_Week",
    "Session_Length",
    "Item_Popularity",
    "Category_Freq",
    "Time_Diff_scaled",
    "Item_Popularity_scaled",
    "Session_Length_scaled",
]


def save_json(obj: dict, path: Path) -> None:
    def jsonable(value):
        if isinstance(value, dict):
            return {str(k): jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [jsonable(v) for v in value]
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return None if np.isnan(value) else round(float(value), 8)
        if isinstance(value, (pd.Timestamp, np.datetime64)):
            return str(value)
        return value

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(jsonable(obj), fh, indent=2)


# ------------------------------------------------------------------- B-1 split
def time_split(df: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict]:
    """24h windows anchored at T = last session-end in the slice.

    test  = (T-24h, T]   val = (T-48h, T-24h]   train = the rest
    Sessions are assigned whole, by their end time - a session never crosses splits.
    """
    session_end = df.groupby("session_id")["timestamp"].max()
    t_max = session_end.max()
    t_val = t_max - WINDOW
    t_train = t_max - 2 * WINDOW

    split_of = pd.Series("train", index=session_end.index)
    split_of[session_end > t_train] = "val"
    split_of[session_end > t_val] = "test"

    df = df.assign(split=df["session_id"].map(split_of))
    splits = {
        name: df[df["split"] == name].drop(columns="split").reset_index(drop=True)
        for name in ("train", "val", "test")
    }
    bounds = {
        "T": t_max,
        "train_end": t_train,
        "val_end": t_val,
        "sessions": {k: int(v["session_id"].nunique()) for k, v in splits.items()},
        "rows": {k: int(len(v)) for k, v in splits.items()},
    }
    for name, part in splits.items():
        print(f"{name:<5} sessions {bounds['sessions'][name]:>7,}  rows {bounds['rows'][name]:>9,}  "
              f"range {part['timestamp'].min()} -> {part['timestamp'].max()}")

    assert bounds["sessions"]["test"] >= MIN_TEST_SESSIONS, (
        f"test split has only {bounds['sessions']['test']:,} sessions "
        f"(< {MIN_TEST_SESSIONS:,}) - stopping: metrics would be meaningless"
    )
    # no overlap between windows (checked on session end times, the split key)
    end_of = {name: session_end[split_of == name] for name in splits}
    assert end_of["train"].max() <= t_train
    assert end_of["val"].min() > t_train and end_of["val"].max() <= t_val
    assert end_of["test"].min() > t_val
    return splits, bounds


# --------------------------------------------------------- B-2+3 encoders/features
def fit_vocab(train: pd.DataFrame) -> tuple[dict[int, int], np.ndarray]:
    """Item ids 1..N by train frequency desc (ties: id asc); 0 = padding, N+1 = UNK."""
    counts = train["item_id"].value_counts().sort_index()  # id asc
    counts = counts.sort_values(ascending=False, kind="mergesort")  # freq desc, ties id asc
    eligible = counts[counts >= MIN_ITEM_CLICKS]
    item_to_idx = {int(item): i + 1 for i, item in enumerate(eligible.index)}
    popularity = np.zeros(len(eligible) + 2, dtype=np.int64)
    popularity[1 : len(eligible) + 1] = eligible.values
    return item_to_idx, popularity


def add_raw_features(
    part: pd.DataFrame,
    item_to_idx: dict[int, int],
    unk_idx: int,
    train_item_counts: pd.Series,
    category_freq: pd.Series,
) -> pd.DataFrame:
    """Encoded item id + the engineered features (unscaled)."""
    part = part.sort_values(["session_id", "timestamp"]).reset_index(drop=True)
    part["item_idx"] = part["item_id"].map(item_to_idx).fillna(unk_idx).astype("int64")

    part["Time_Diff"] = (
        part.groupby("session_id")["timestamp"].diff().dt.total_seconds().fillna(0).clip(lower=0)
    )
    part["Hour_of_Day"] = part["timestamp"].dt.hour
    part["Day_of_Week"] = part["timestamp"].dt.day_of_week
    part["Session_Length"] = part.groupby("session_id")["timestamp"].transform("size")

    pop = part["item_id"].map(train_item_counts).fillna(0.0)
    part["Item_Popularity"] = np.where(part["item_idx"] == unk_idx, 0.0, pop)
    part["Category_Freq"] = part["category"].map(category_freq).fillna(0.0)
    return part


def add_scaled_features(part: pd.DataFrame, scalers: dict[str, StandardScaler]) -> pd.DataFrame:
    """log1p + StandardScaler (params fit on train only)."""
    for name in SCALED_FEATURES:
        log_values = np.log1p(part[name].to_numpy(dtype="float64")).reshape(-1, 1)
        part[f"{name}_scaled"] = scalers[name].transform(log_values)
    return part


# ------------------------------------------------------------------------ plots
def plot_time_diff(train: pd.DataFrame, out_path: Path) -> None:
    values = train["Time_Diff"].to_numpy()
    cap = np.percentile(values, 99) if len(values) else 1
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].hist(np.clip(values, 0, cap), bins=80)
    ax[0].set_title(f"Time_Diff raw (clipped at p99 = {cap:.0f}s)")
    ax[1].hist(np.log1p(values), bins=80)
    ax[1].set_title("log1p(Time_Diff)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_hour_weekday(train: pd.DataFrame, out_path: Path) -> None:
    pivot = (
        train.groupby(["Day_of_Week", "Hour_of_Day"]).size().unstack(fill_value=0)
        .reindex(index=range(7), columns=range(24), fill_value=0)
    )
    fig, ax = plt.subplots(figsize=(14, 4))
    im = ax.imshow(pivot.values, aspect="auto", cmap="viridis")
    ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("hour of day (UTC)")
    ax.set_title("Clicks by hour x weekday (train)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_transition_top30(train: pd.DataFrame, out_path: Path) -> None:
    top = train["item_idx"].value_counts().head(30)
    items = top.index.tolist()
    position = {item: i for i, item in enumerate(items)}
    nxt = train.groupby("session_id")["item_idx"].shift(-1)
    pairs = pd.DataFrame({"a": train["item_idx"], "b": nxt}).dropna()
    pairs = pairs[pairs["a"].isin(position) & pairs["b"].isin(position)]
    matrix = np.zeros((len(items), len(items)))
    for a, b in zip(pairs["a"], pairs["b"]):
        matrix[position[a], position[b]] += 1

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(np.log1p(matrix), cmap="magma")
    labels = [str(i) for i in items]
    ax.set_xticks(range(len(items)), labels, rotation=90, fontsize=6)
    ax.set_yticks(range(len(items)), labels, fontsize=6)
    ax.set_title("Top-30 item transition matrix, log1p counts (train)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------- main
def main() -> None:
    np.random.seed(SEED)
    PLOTS.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(CLEANED)
    print(f"cleaned slice: {len(df):,} rows, {df['session_id'].nunique():,} sessions")

    # B-1 split
    splits, bounds = time_split(df)

    # everything below is fit on train only
    train = splits["train"]
    item_to_idx, popularity = fit_vocab(train)
    n_items = len(item_to_idx)
    unk_idx = n_items + 1
    vocab_size = n_items + 2
    train_item_counts = train["item_id"].value_counts()
    category_freq = train["category"].value_counts(normalize=True)
    print(f"vocab: {n_items:,} items (+padding, UNK={unk_idx}), vocab_size={vocab_size}")

    scalers: dict[str, StandardScaler] = {}
    prepared = {
        name: add_raw_features(part, item_to_idx, unk_idx, train_item_counts, category_freq)
        for name, part in splits.items()
    }
    for name in SCALED_FEATURES:
        col = np.log1p(prepared["train"][name].to_numpy(dtype="float64")).reshape(-1, 1)
        scalers[name] = StandardScaler().fit(col)
    prepared = {name: add_scaled_features(part, scalers) for name, part in prepared.items()}

    # gates
    for name in SCALED_FEATURES:
        col = prepared["train"][f"{name}_scaled"]
        assert abs(col.mean()) < 1e-6 and abs(col.std(ddof=0) - 1) < 1e-6, \
            f"{name}_scaled not standardized on train"
    all_idx = pd.concat([p["item_idx"] for p in prepared.values()])
    assert all_idx.min() >= 0 and all_idx.max() <= unk_idx, "item_idx out of range"
    idx_to_item = {i: item for item, i in item_to_idx.items()}
    head = prepared["train"].head(1000)
    in_vocab = head["item_idx"] != unk_idx
    decoded = head.loc[in_vocab, "item_idx"].map(idx_to_item)
    assert (decoded.to_numpy() == head.loc[in_vocab, "item_id"].to_numpy()).all(), \
        "decode round-trip failed"

    # save prepared parquets
    for name, part in prepared.items():
        part.to_parquet(PROCESSED / f"{name}.parquet", index=False)

    # encoded session lists for the models / Colab
    sessions = {}
    for name, part in prepared.items():
        sessions[name] = [
            list(map(int, group.tolist()))
            for _, group in part.groupby("session_id", sort=False)["item_idx"]
        ]
        with open(PROCESSED / f"sessions_{name}.pkl", "wb") as fh:
            pickle.dump(sessions[name], fh)
    print(f"sessions: { {k: len(v) for k, v in sessions.items()} }")

    # UNK rates (rows and next-item targets)
    prep_stats = {"splits": {}, "vocab": {"n_items": n_items, "vocab_size": vocab_size,
                                         "min_item_clicks": MIN_ITEM_CLICKS}, "bounds": {
        k: (str(v) if not isinstance(v, dict) else v) for k, v in bounds.items()}}
    for name, part in prepared.items():
        target = part.groupby("session_id")["item_idx"].shift(-1).dropna()
        prep_stats["splits"][name] = {
            "rows": int(len(part)),
            "sessions": int(part["session_id"].nunique()),
            "items": int(part["item_id"].nunique()),
            "time_min": part["timestamp"].min(),
            "time_max": part["timestamp"].max(),
            "unk_rows": int((part["item_idx"] == unk_idx).sum()),
            "unk_row_rate": float((part["item_idx"] == unk_idx).mean()),
            "target_unk_rate": float((target == unk_idx).mean()),
        }
        print(f"{name:<5} UNK rows {prep_stats['splits'][name]['unk_row_rate']:.2%}  "
              f"UNK targets {prep_stats['splits'][name]['target_unk_rate']:.2%}")
    prep_stats["feature_columns"] = FEATURE_COLUMNS
    prep_stats["scalers"] = {
        name: {"mean": float(sc.mean_[0]), "scale": float(sc.scale_[0])}
        for name, sc in scalers.items()
    }
    save_json(prep_stats, ARTIFACTS / "stats_after_prep.json")

    # encoders + popularity
    encoders = {
        "item_to_idx": item_to_idx,
        "idx_to_item": idx_to_item,
        "unk_idx": unk_idx,
        "vocab_size": vocab_size,
        "min_item_clicks": MIN_ITEM_CLICKS,
        "category_freq": category_freq.to_dict(),
        "scalers": {
            name: {"mean": float(sc.mean_[0]), "scale": float(sc.scale_[0])}
            for name, sc in scalers.items()
        },
        "scaled_features": SCALED_FEATURES,
        "feature_columns": FEATURE_COLUMNS,
        "split_bounds": {"T": str(bounds["T"]), "train_end": str(bounds["train_end"]),
                         "val_end": str(bounds["val_end"])},
        "seed": SEED,
    }
    save_json(encoders, ARTIFACTS / "encoders.json")
    np.save(ARTIFACTS / "popularity.npy", popularity)

    # after-preparation visuals
    plot_time_diff(prepared["train"], PLOTS / "time_diff_log1p.png")
    plot_hour_weekday(prepared["train"], PLOTS / "hour_weekday_heatmap.png")
    plot_transition_top30(prepared["train"], PLOTS / "transition_top30.png")

    print("\nGate B passed.")


if __name__ == "__main__":
    main()
