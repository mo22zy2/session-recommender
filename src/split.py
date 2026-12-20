import os
import pandas as pd


def main():
    path = "data/processed/clean.parquet"
    if not os.path.exists(path):
        raise FileNotFoundError(
            "Missing data/processed/clean.parquet; provide the cleaned input first"
        )
    df = pd.read_parquet(path)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True)
    last = df.groupby("SessionID")["Timestamp"].max()
    end = last.max().normalize()
    test_start = end
    val_start = end - pd.Timedelta(days=1)
    test_ids = set(last[last >= test_start].index)
    val_ids = set(last[(last >= val_start) & (last < test_start)].index)
    os.makedirs("data/processed", exist_ok=True)
    df[~df.SessionID.isin(test_ids | val_ids)].to_parquet(
        "data/processed/train.parquet", index=False
    )
    df[df.SessionID.isin(val_ids)].to_parquet("data/processed/val.parquet", index=False)
    df[df.SessionID.isin(test_ids)].to_parquet(
        "data/processed/test.parquet", index=False
    )
    print("Produced train, val, and test parquet splits")


if __name__ == "__main__":
    main()
