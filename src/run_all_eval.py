"""Load saved models, select the hybrid weight and evaluate on test sessions."""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from evaluate import evaluate, make_prefixes, rank_items
from hybrid import blend, choose_alpha, gru_scores, weighted_blend
from model_sknn import score_sknn
from model_srsan import load_srsan, score_srsan
from models_mining import score_popularity, score_prefixspan, score_rules
from plot_metrics import plot_metrics

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["Popularity", "Rules", "PrefixSpan", "Session-KNN", "GRU4Rec", "SR-SAN", "Hybrid"]


class GRU4Rec(torch.nn.Module):
    def __init__(self, n_items):
        super().__init__()
        self.embedding = torch.nn.Embedding(n_items + 2, 128, padding_idx=0)
        self.gru = torch.nn.GRU(128, 128, batch_first=True)
        self.linear = torch.nn.Linear(128, n_items + 2)

    def forward(self, items):
        hidden, _ = self.gru(self.embedding(items))
        return self.linear(hidden[:, -1])


def load_gru(n_items):
    path = ROOT / "artifacts/gru4rec.pt"
    if not path.exists():
        return None
    model = GRU4Rec(n_items)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model_state", state))
    return model.eval()


def load_sessions(split):
    frame = pd.read_parquet(ROOT / f"data/for_colab/{split}.parquet")
    return [list(items) for items in frame["items"]]


def load_models():
    torch.set_num_threads(1)
    folder = ROOT / "artifacts"
    mining = joblib.load(folder / "mining_models.joblib")
    knn = joblib.load(folder / "sknn.joblib")
    n_items = json.loads((folder / "n_items.json").read_text())["n_items"]
    popularity = mining["popularity"]
    catalog = sorted(range(1, n_items + 1), key=lambda i: (-popularity.get(i, 0), i))
    alpha_path = folder / "hybrid_alpha.json"
    alpha = json.loads(alpha_path.read_text())["alpha"] if alpha_path.exists() else 0.5
    return {
        "mining": mining,
        "knn": knn,
        "n_items": n_items,
        "catalog": catalog,
        "gru": load_gru(n_items),
        "san": load_srsan(),
        "alpha": alpha,
    }


def score_model(name, prefix, models):
    mining = models["mining"]
    popularity = mining["popularity"]
    n_items = models["n_items"]
    if name == "Popularity":
        return score_popularity(popularity, prefix)
    if name == "Rules":
        return score_rules(mining["rules"], popularity, prefix)
    if name == "PrefixSpan":
        return score_prefixspan(mining["patterns"], popularity, prefix)
    if name == "Session-KNN":
        return score_sknn(models["knn"], prefix)
    if name == "GRU4Rec":
        return gru_scores(models["gru"], prefix, n_items) if models["gru"] is not None else None
    if name == "SR-SAN":
        return score_srsan(models["san"], prefix, n_items) if models["san"] is not None else None
    if name == "Hybrid":
        knn = score_model("Session-KNN", prefix, models)
        if len(prefix) <= 2:
            return blend(score_model("Rules", prefix, models),
                         score_model("PrefixSpan", prefix, models), knn)
        gru = score_model("GRU4Rec", prefix, models)
        return weighted_blend(gru, knn, models["alpha"]) if gru is not None else None
    raise ValueError(f"Unknown model: {name}")


def predict(name, prefix, models):
    scores = score_model(name, prefix, models)
    if scores is None:
        return None
    return rank_items(scores, prefix, models["catalog"], models["n_items"])


def main():
    models = load_models()
    if models["gru"] is None or models["san"] is None:
        raise FileNotFoundError("Place gru4rec.pt and srsan.pt in artifacts/ first.")

    val = load_sessions("val")
    models["alpha"] = choose_alpha(
        lambda p: score_model("GRU4Rec", p, models),
        lambda p: score_model("Session-KNN", p, models),
        val, models["n_items"],
    )
    rows = make_prefixes(load_sessions("test"))
    results = {}
    for name in MODELS:
        print(f"Evaluating {name}", flush=True)
        results[name] = evaluate(lambda p: predict(name, p, models), rows)

    folder = ROOT / "artifacts"
    (folder / "hybrid_alpha.json").write_text(json.dumps({"alpha": models["alpha"]}, indent=2))
    (folder / "metrics.json").write_text(json.dumps(results, indent=2))
    assets = ROOT / "assets"
    assets.mkdir(exist_ok=True)
    x = np.arange(len(MODELS))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - 0.15, [results[n]["Recall@10"] for n in MODELS], 0.3, label="Recall@10")
    ax.bar(x + 0.15, [results[n]["MRR@10"] for n in MODELS], 0.3, label="MRR@10")
    ax.set_xticks(x, MODELS, rotation=30)
    ax.legend()
    fig.tight_layout()
    fig.savefig(assets / "metrics_comparison.png")
    plt.close(fig)
    plot_metrics(results, assets)
    print("Saved metrics, hybrid weight and comparison plots")


if __name__ == "__main__":
    main()
