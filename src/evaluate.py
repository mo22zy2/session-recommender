import json
import os
import time
import numpy as np
import pandas as pd


def load_sessions(path):
    df = pd.read_parquet(path)
    if "items" in df.columns:
        return [list(x) for x in df["items"]]
    return [g.sort_values("Timestamp")["ItemID"].tolist() for _, g in df.groupby("SessionID")]


class Prefix(list):
    """An item prefix with optional observed click features."""

    def __init__(self, items, features=None):
        super().__init__(items)
        self.features = features


def make_prefixes(sessions, max_samples=20000, seed=42, feature_sessions=None):
    sizes = np.array([max(0, len(s) - 1) for s in sessions], dtype=np.int64)
    ends = sizes.cumsum()
    total = int(ends[-1]) if len(ends) else 0
    positions = range(total)
    if total > max_samples:
        positions = np.random.default_rng(seed).choice(total, max_samples, replace=False)
    rows = []
    for position in positions:
        index = int(np.searchsorted(ends, position, side="right"))
        end = int(position - (ends[index - 1] if index else 0) + 1)
        session = sessions[index]
        features = None
        if feature_sessions is not None:
            features = {key: values[:end] for key, values in feature_sessions[index].items()}
        rows.append((Prefix(session[:end], features), session[end]))
    return rows


def evaluate(predict_fn, sessions=None, *, rows=None):
    if rows is None:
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
        prediction = list(dict.fromkeys(
            item for item in predict_fn(prefix) if item not in seen
        ))[:10]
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


def catalog_scores(scores, n_items):
    """Return scores for IDs 1..N. Missing sparse scores have value zero."""
    if isinstance(scores, np.ndarray):
        return scores
    values = np.zeros(n_items, dtype=np.float32)
    for item, score in scores.items():
        if 1 <= item <= n_items:
            values[item - 1] = score
    return values


def rank_scores(scores, prefix, n_items, k=10):
    values = catalog_scores(scores, n_items).copy()
    for item in set(prefix):
        if 1 <= item <= n_items:
            values[item - 1] = -np.inf
    # Include all ties at the cutoff, then break ties by ascending item ID.
    count = min(k, int(np.isfinite(values).sum()))
    if not count:
        return []
    cutoff = np.partition(values, len(values) - count)[len(values) - count]
    candidates = np.flatnonzero(values >= cutoff)
    order = np.lexsort((candidates, -values[candidates]))[:count]
    return (candidates[order] + 1).tolist()


def top10(score_fn, prefix, n_items=None):
    scores = score_fn(prefix)
    if n_items is not None:
        return rank_scores(scores, prefix, n_items)
    seen = set(prefix)
    return [item for item, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0])) if item not in seen][:10]


def save_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(value, f, indent=2)


if __name__ == "__main__":
    print("evaluate.py provides the shared evaluation function")
