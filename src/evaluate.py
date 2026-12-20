import json
import os
import time
import numpy as np
import pandas as pd


def load_sessions(path):
    """Load encoded sequences or reconstruct sessions from click rows."""
    df = pd.read_parquet(path)
    if "items" in df.columns:
        return [list(x) for x in df["items"]]
    return [
        g.sort_values("Timestamp")["ItemID"].tolist()
        for _, g in df.groupby("SessionID")
    ]


def make_prefixes(sessions, max_samples=20000, seed=42):
    """Create prefix-target pairs and sample them deterministically if needed."""
    rows = []
    for session in sessions:
        for end in range(1, len(session)):
            rows.append((session[:end], session[end]))
    if len(rows) > max_samples:
        rng = np.random.default_rng(seed)
        rows = [rows[i] for i in rng.choice(len(rows), max_samples, replace=False)]
    return rows


def evaluate(predict_fn, sessions):
    """Measure ranking quality and prediction time for session prefixes."""
    rows = make_prefixes(sessions)
    hits = 0
    reciprocal = 0.0
    elapsed = 0.0
    hits_at_5 = 0
    reciprocal_at_5 = 0.0
    ndcg = 0.0
    recommended = set()
    groups = {"1-2": [], "3-5": [], "6+": []}
    for prefix, target in rows:
        start = time.perf_counter()
        seen = set(prefix)
        prediction = list(
            dict.fromkeys(item for item in predict_fn(prefix) if item not in seen)
        )[:10]
        elapsed += time.perf_counter() - start
        recommended.update(prediction)
        rank = prediction.index(target) + 1 if target in prediction else 0
        if 0 < rank <= 5:
            hits_at_5 += 1
            reciprocal_at_5 += 1 / rank
        if rank:
            ndcg += 1 / np.log2(rank + 1)
        hits += int(rank > 0)
        reciprocal += 1.0 / rank if rank else 0.0
        key = "1-2" if len(prefix) <= 2 else "3-5" if len(prefix) <= 5 else "6+"
        groups[key].append((rank > 0, 1.0 / rank if rank else 0.0))
    n = max(1, len(rows))
    result = {
        "Recall@10": hits / n,
        "MRR@10": reciprocal / n,
        "Recall@5": hits_at_5 / n,
        "MRR@5": reciprocal_at_5 / n,
        "NDCG@10": ndcg / n,
        "Precision@10": hits / (10 * n),
        "Recommended items": len(recommended),
        "avg_ms": elapsed * 1000.0 / n,
        "prefixes": len(rows),
    }
    for key, values in groups.items():
        result[key] = {
            "Recall@10": float(np.mean([x[0] for x in values])) if values else 0.0,
            "MRR@10": float(np.mean([x[1] for x in values])) if values else 0.0,
            "count": len(values),
        }
    return result


def top10(score_fn, prefix):
    """Return the ten highest-scoring items not already in the prefix."""
    scores = score_fn(prefix)
    seen = set(prefix)
    return [
        item
        for item, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        if item not in seen
    ][:10]


def save_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(value, f, indent=2)


if __name__ == "__main__":
    print("evaluate.py provides the shared evaluation function")
