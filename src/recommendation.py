"""Shared model loading and scoring for evaluation and dashboards."""
import json
from pathlib import Path

import joblib
import torch

from evaluate import rank_scores
from hybrid import gru_scores, weighted_blend
from model_gru import load_gru
from model_sknn import score_sknn
from model_srsan import load_srsan, score_srsan
from model_trans4rec import load_trans4rec, score_trans4rec, trans4_metadata
from models_mining import score_popularity, score_rules, score_prefixspan

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["Popularity", "Rules", "PrefixSpan", "Session-KNN", "GRU4Rec", "SR-SAN",
          "Transformers4Rec", "Hybrid"]


def load_bundle():
    torch.set_num_threads(1)
    folder = ROOT / "artifacts"
    mining = joblib.load(folder / "mining_models.joblib")
    sknn = joblib.load(folder / "sknn.joblib")
    n = json.loads((folder / "n_items.json").read_text())["n_items"]
    alpha_path = folder / "hybrid_alpha.json"
    settings = json.loads(alpha_path.read_text()) if alpha_path.exists() else {}
    alpha = settings.get("alpha", 0) if settings.get("policy") == "global-gru-knn-v1" else 0
    return {"mining": mining, "sknn": sknn, "n": n, "gru": load_gru(n),
            "san": load_srsan(), "trans4": load_trans4rec(),
            "metadata": trans4_metadata(), "alpha": alpha}


def score_model(bundle, name, prefix):
    mining, n = bundle["mining"], bundle["n"]
    pop = mining["popularity"]
    if name == "Popularity":
        return score_popularity(pop, prefix)
    if name == "Rules":
        return score_rules(mining["rules"], pop, prefix)
    if name == "PrefixSpan":
        return score_prefixspan(mining["patterns"], pop, prefix)
    if name == "Session-KNN":
        return score_sknn(bundle["sknn"], prefix)
    if name == "GRU4Rec" and bundle["gru"] is not None:
        return gru_scores(bundle["gru"], prefix, n)
    if name == "SR-SAN" and bundle["san"] is not None:
        return score_srsan(bundle["san"], prefix, n)
    if name == "Transformers4Rec" and bundle["trans4"] is not None:
        return score_trans4rec(bundle["trans4"], prefix, bundle["metadata"])
    if name == "Hybrid":
        neighbors = score_model(bundle, "Session-KNN", prefix)
        if bundle["alpha"] == 0:
            return neighbors
        neural = score_model(bundle, "GRU4Rec", prefix)
        if neural is not None:
            return weighted_blend(neural, neighbors, bundle["alpha"], n)
    return None


def predictions(bundle, prefix):
    results = {}
    for name in MODELS:
        scores = score_model(bundle, name, prefix)
        results[name] = rank_scores(scores, prefix, bundle["n"]) if scores is not None else None
    return results


def explain(bundle, name, prefix, item):
    mining = bundle["mining"]
    if name == "Popularity":
        return f"{mining['popularity'].get(item, 0)} training clicks in the mining sample."
    if name == "Rules":
        stats = mining.get("rule_stats", {}).get(prefix[-1], {}).get(item)
        if stats:
            return f"Transition from {prefix[-1]} · confidence {stats['confidence']:.2f}, lift {stats['lift']:.2f}."
        return "No stored transition for this pair."
    if name == "PrefixSpan":
        matches = []
        for length in (2, 1):
            if len(prefix) >= length:
                key = "|".join(map(str, list(prefix[-length:]) + [item]))
                support = mining["patterns"].get(key)
                if support:
                    matches.append(f"{key} (support {support})")
        return "Matching patterns: " + ", ".join(matches) if matches else "No exact stored pattern; ranking may use fallback scores."
    if name == "Session-KNN":
        from model_sknn import score_sknn
        parts = []
        for clicked, weight in zip(reversed(prefix[-3:]), (1, .7, .4)):
            value = score_sknn(bundle["sknn"], [clicked]).get(item, 0)
            if value:
                parts.append(f"{clicked}: {weight * value:.2f}")
        return "Weighted cosine contributions · " + (", ".join(parts) or "none")
    if name == "Hybrid":
        return f"Normalized GRU weight {bundle['alpha']:.1f}, KNN weight {1 - bundle['alpha']:.1f}."
    if name == "Transformers4Rec":
        return "Sequence and click features inform the model score. Interactive times are unknown."
    return "Ranked by the neural model using the observed item sequence."
