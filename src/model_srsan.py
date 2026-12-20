import json
import os
from pathlib import Path
import joblib
import numpy as np
import torch
from torch import nn


class SR_SAN(nn.Module):
    """Small self-attention next-item model adapted to this project's IDs."""

    def __init__(self, n_items, hidden=96, heads=2, layers=1):
        super().__init__()
        self.embedding = nn.Embedding(n_items + 2, hidden, padding_idx=0)
        layer = nn.TransformerEncoderLayer(hidden, heads, hidden * 4, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.output = nn.Linear(hidden, n_items + 2)

    def forward(self, items):
        padding = items.eq(0)
        hidden = self.encoder(self.embedding(items), src_key_padding_mask=padding)
        positions = torch.arange(items.size(1), device=items.device)
        last_positions = (
            positions.expand_as(items).masked_fill(padding, -1).max(dim=1).values
        )
        last = hidden[torch.arange(items.size(0), device=items.device), last_positions]
        return self.output(last)


def load_srsan(path="artifacts/srsan.pt"):
    """Load the trained attention model for CPU inference when available."""
    if not os.path.isabs(path):
        path = Path(__file__).resolve().parents[1] / path
    if not os.path.exists(path):
        return None
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = SR_SAN(
        saved["n_items"],
        saved.get("hidden", 96),
        saved.get("heads", 2),
        saved.get("layers", 1),
    )
    model.load_state_dict(saved["model_state"])
    model.eval()
    return model


def score_srsan(model, prefix, n_items):
    """Score known items from the latest 30 clicks."""
    if model is None or not prefix:
        return {}
    values = torch.tensor([prefix[-30:]], dtype=torch.long)
    with torch.no_grad():
        logits = model(values)[0]
    return {item: float(logits[item]) for item in range(1, n_items + 1)}


if __name__ == "__main__":
    print("model_srsan.py provides optional CPU SR-SAN inference")
