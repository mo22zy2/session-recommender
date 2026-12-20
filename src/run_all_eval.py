import json
import os
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from evaluate import evaluate, top10
from models_mining import score_popularity, score_rules, score_prefixspan
from model_sknn import score_sknn
from model_srsan import load_srsan, score_srsan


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
    model = GRU4Rec(n_items)
    path = "artifacts/gru4rec.pt"
    path = Path(__file__).resolve().parents[1] / path
    if not os.path.exists(path):
        return None
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model_state", state))
    model.eval()
    return model


def main():
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[1]
    val = [
        list(x) for x in pd.read_parquet(root / "data/for_colab/val.parquet")["items"]
    ]
    test = [
        list(x) for x in pd.read_parquet(root / "data/for_colab/test.parquet")["items"]
    ]
    mining = joblib.load(root / "artifacts/mining_models.joblib")
    sknn = joblib.load(root / "artifacts/sknn.joblib")
    n_items = json.load(open(root / "artifacts/n_items.json"))["n_items"]
    gru = load_gru(n_items)
    srsan = load_srsan()
    scores = {
        "Popularity": lambda p: score_popularity(mining["popularity"], p),
        "Rules": lambda p: score_rules(mining["rules"], mining["popularity"], p),
        "PrefixSpan": lambda p: score_prefixspan(
            mining["patterns"], mining["popularity"], p
        ),
        "SKNN": lambda p: score_sknn(sknn, p),
    }
    if gru is None:
        raise FileNotFoundError(
            "Download artifacts/gru4rec.pt from Colab before evaluation"
        )
    from hybrid import gru_scores, weighted_blend, blend

    scores["GRU4Rec"] = lambda p: gru_scores(gru, p, n_items)
    if srsan is not None:
        scores["SR-SAN"] = lambda p: score_srsan(srsan, p, n_items)
    alpha = 0.5
    if gru is not None:
        from hybrid import choose_alpha

        alpha = choose_alpha({"gru": scores["GRU4Rec"], "sknn": scores["SKNN"]}, val)
    (root / "artifacts/hybrid_alpha.json").write_text(json.dumps({"alpha": alpha}))

    def hybrid_score(prefix):
        if len(prefix) <= 2:
            return blend(
                scores["Rules"](prefix),
                scores["PrefixSpan"](prefix),
                scores["SKNN"](prefix),
            )
        return weighted_blend(scores["GRU4Rec"](prefix), scores["SKNN"](prefix), alpha)

    def _predict(name):
        return lambda p: top10(scores[name], p)

    results = {}
    for name in scores:
        print(f"Evaluating {name}", flush=True)
        results[name] = evaluate(_predict(name), test)
    print("Evaluating Hybrid", flush=True)
    results["Hybrid"] = evaluate(lambda p: top10(hybrid_score, p), test)
    os.makedirs(root / "artifacts", exist_ok=True)
    json.dump(results, open(root / "artifacts/metrics.json", "w"), indent=2)
    os.makedirs(root / "assets", exist_ok=True)
    names = list(results)
    plt.figure(figsize=(10, 5))
    x = np.arange(len(names))
    plt.bar(x - 0.15, [results[n]["Recall@10"] for n in names], 0.3, label="Recall@10")
    plt.bar(x + 0.15, [results[n]["MRR@10"] for n in names], 0.3, label="MRR@10")
    plt.xticks(x, names, rotation=30)
    plt.legend()
    plt.tight_layout()
    plt.savefig(root / "assets/metrics_comparison.png")
    plt.close()
    print("Produced artifacts/metrics.json and assets/metrics_comparison.png")


def _blend(parts, weights=None):
    out = {}
    normalized = []
    for part in parts:
        if not part:
            continue
        values = np.array(list(part.values()), dtype=float)
        lo, hi = values.min(), values.max()
        normalized.append(
            {k: (v - lo) / (hi - lo) if hi > lo else 0.0 for k, v in part.items()}
        )
    if weights is None:
        weights = [1 / len(normalized)] * len(normalized)
    for part, weight in zip(normalized, weights):
        for k, v in part.items():
            out[k] = out.get(k, 0) + v * weight
    return out


if __name__ == "__main__":
    main()
