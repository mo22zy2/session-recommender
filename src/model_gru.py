"""CPU inference for the Colab-trained GRU."""
from pathlib import Path

import torch


class GRU4Rec(torch.nn.Module):
    def __init__(self, n_items):
        super().__init__()
        self.embedding = torch.nn.Embedding(n_items + 2, 128, padding_idx=0)
        self.gru = torch.nn.GRU(128, 128, batch_first=True)
        self.linear = torch.nn.Linear(128, n_items + 2)

    def forward(self, x):
        hidden, _ = self.gru(self.embedding(x))
        return self.linear(hidden[:, -1])


def load_gru(n_items):
    path = Path(__file__).resolve().parents[1] / "artifacts/gru4rec.pt"
    if not path.exists():
        return None
    model = GRU4Rec(n_items)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model_state", state))
    return model.eval()
