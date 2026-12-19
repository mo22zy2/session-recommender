"""Evaluate every available model on the same sampled prefixes and catalog."""
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from evaluate import evaluate, make_prefixes, rank_scores
from hybrid import choose_alpha
from recommendation import MODELS, load_bundle, score_model

ROOT = Path(__file__).resolve().parents[1]
VAL_LIMIT = 2000


def load_rows(split, limit=20000):
    sessions = [list(x) for x in pd.read_parquet(
        ROOT / f"data/for_colab/{split}.parquet")["items"]]
    path = ROOT / f"data/for_colab/{split}_trans4.parquet"
    features = None
    if path.exists():
        frame = pd.read_parquet(path)
        if [list(x) for x in frame["item_id"]] != sessions:
            raise ValueError(f"{split}: Transformers4Rec features are not aligned")
        features = frame.drop(columns="item_id").to_dict("records")
    return make_prefixes(sessions, limit, 42, features)


def fingerprint(rows):
    digest = hashlib.sha256()
    for prefix, target in rows:
        digest.update(json.dumps([[int(i) for i in prefix], int(target)], separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def main():
    torch.set_num_threads(1)
    bundle = load_bundle()
    n = bundle["n"]
    val = load_rows("val", VAL_LIMIT)
    test = load_rows("test")
    if bundle["gru"] is not None:
        print(f"Selecting hybrid on {len(val)} validation prefixes", flush=True)
        alpha, validation = choose_alpha(
            lambda p: score_model(bundle, "GRU4Rec", p),
            lambda p: score_model(bundle, "Session-KNN", p), val, n)
    else:
        alpha, validation = 0.0, {}
    bundle["alpha"] = alpha
    folder = ROOT / "artifacts"
    settings = {
        "policy": "global-gru-knn-v1", "alpha": alpha, "validation_recall": validation,
        "validation_prefixes": len(val),
    }
    results = {}
    unavailable = []
    for name in MODELS:
        if (name == "GRU4Rec" and bundle["gru"] is None or
            name == "SR-SAN" and bundle["san"] is None or
            name == "Transformers4Rec" and bundle["trans4"] is None):
            unavailable.append(name)
            continue
        print(f"Evaluating {name} on {len(test)} shared test prefixes", flush=True)
        def predict(prefix):
            return rank_scores(score_model(bundle, name, prefix), prefix, n)
        results[name] = evaluate(predict, rows=test)
    protocol = {
        "seed": 42, "catalog": f"encoded train IDs 1..{n}",
        "excluded": "prefix items, padding and unknown IDs",
        "unknown_or_seen_targets": "counted as misses",
        "tie_break": "ascending encoded ID", "validation_prefixes": len(val),
        "test_prefixes": len(test), "validation_sha256": fingerprint(val),
        "test_sha256": fingerprint(test), "unavailable_models": unavailable,
    }
    (folder / "hybrid_alpha.json").write_text(json.dumps(settings, indent=2))
    (folder / "evaluation_protocol.json").write_text(json.dumps(protocol, indent=2))
    (folder / "metrics.json").write_text(json.dumps(results, indent=2))
    names = list(results)
    x = np.arange(len(names))
    plt.figure(figsize=(11, 5))
    plt.bar(x - .18, [results[n]["Recall@10"] for n in names], .36, label="Recall@10")
    plt.bar(x + .18, [results[n]["MRR@10"] for n in names], .36, label="MRR@10")
    plt.xticks(x, names, rotation=25, ha="right")
    plt.legend()
    plt.tight_layout()
    (ROOT / "assets").mkdir(exist_ok=True)
    plt.savefig(ROOT / "assets/metrics_comparison.png")
    plt.close()
    print("Produced metrics, evaluation protocol, hybrid weights and comparison plot")


if __name__ == "__main__":
    main()
