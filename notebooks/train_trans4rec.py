"""Train the optional Transformers4Rec model in a separate environment."""
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluate import make_prefixes, rank_scores
from model_trans4rec import MAX_LEN, build_model, trans4_inputs, trans4_metadata


class Clicks(Dataset):
    def __init__(self, records, metadata):
        self.records = records
        self.metadata = metadata

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        from evaluate import Prefix
        prefix = Prefix(record["item_id"][:MAX_LEN],
                        {k: v[:MAX_LEN] for k, v in record.items() if k != "item_id"})
        return {k: v[0] for k, v in trans4_inputs(prefix, self.metadata).items()}


def training_windows(records):
    windows = []
    for record in records:
        length = len(record["item_id"])
        # One overlapping click preserves the next-item boundary.
        for start in range(0, max(0, length - 1), MAX_LEN - 1):
            windows.append({k: v[start:start + MAX_LEN] for k, v in record.items()})
    return windows


def validation(model, records, metadata, device):
    sessions = [r["item_id"] for r in records]
    features = [{k: v for k, v in r.items() if k != "item_id"} for r in records]
    rows = make_prefixes(sessions, 2000, 42, features)
    hits = 0
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(rows), 64):
            batch = rows[start:start + 64]
            inputs = [trans4_inputs(prefix, metadata) for prefix, _ in batch]
            inputs = {k: torch.cat([x[k] for x in inputs]).to(device) for k in inputs[0]}
            logits = model(inputs)[:, 1:metadata["n_items"] + 1].cpu().numpy()
            for (prefix, target), scores in zip(batch, logits):
                hits += target in rank_scores(scores, prefix, metadata["n_items"])
    return hits / max(1, len(rows))


def main():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    metadata = trans4_metadata()
    train = pd.read_parquet(ROOT / "data/for_colab/train_trans4.parquet").to_dict("records")
    val = pd.read_parquet(ROOT / "data/for_colab/val_trans4.parquet").to_dict("records")
    model = build_model(ROOT / "artifacts/trans4_schema.json").to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(Clicks(training_windows(train), metadata), batch_size=128, shuffle=True)
    best = -1
    for epoch in range(5):
        model.train()
        for inputs in loader:
            inputs = {k: v.to(device) for k, v in inputs.items()}
            optimizer.zero_grad()
            loss = model(inputs, training=True)["loss"]
            loss.backward()
            optimizer.step()
        recall = validation(model, val, metadata, device)
        print(f"Epoch {epoch + 1}: validation Recall@10={recall:.4f}", flush=True)
        if recall > best:
            best = recall
            torch.save({k: v.cpu() for k, v in model.state_dict().items()},
                       ROOT / "artifacts/trans4rec.pt")
    print("Saved artifacts/trans4rec.pt")


if __name__ == "__main__":
    main()
