"""Shared ranking and next-item evaluation."""
import time

import numpy as np


def make_prefixes(sessions, max_samples=20000, seed=42):
    rows = [
        (session[:end], session[end])
        for session in sessions
        for end in range(1, len(session))
    ]
    if len(rows) > max_samples:
        rng = np.random.default_rng(seed)
        rows = [rows[i] for i in rng.choice(len(rows), max_samples, replace=False)]
    return rows


def rank_items(scores, prefix, catalog, n_items, k=10):
    """Rank scored items, then fill gaps from the popularity-ordered catalog."""
    used = set(prefix)
    ranked = []
    for item, _ in sorted(scores.items(), key=lambda pair: (-pair[1], pair[0])):
        if 1 <= item <= n_items and item not in used:
            ranked.append(item)
            used.add(item)
            if len(ranked) == k:
                return ranked
    for item in catalog:
        if item not in used:
            ranked.append(item)
            used.add(item)
            if len(ranked) == k:
                break
    return ranked


def evaluate(predict_fn, rows):
    """Measure ranking quality on a shared list of prefix-target pairs."""
    hits = 0
    reciprocal = 0.0
    ndcg = 0.0
    elapsed = 0.0
    recommended = set()
    groups = {"1-2": [], "3-5": [], "6+": []}

    for prefix, target in rows:
        start = time.perf_counter()
        prediction = predict_fn(prefix)
        elapsed += time.perf_counter() - start
        recommended.update(prediction)
        rank = prediction.index(target) + 1 if target in prediction else 0
        hit = int(rank > 0)
        rr = 1 / rank if rank else 0.0
        hits += hit
        reciprocal += rr
        ndcg += 1 / np.log2(rank + 1) if rank else 0.0
        group = "1-2" if len(prefix) <= 2 else "3-5" if len(prefix) <= 5 else "6+"
        groups[group].append((hit, rr))

    n = max(1, len(rows))
    result = {
        "Recall@10": hits / n,
        "MRR@10": reciprocal / n,
        "NDCG@10": ndcg / n,
        "Precision@10": hits / (10 * n),
        "Recommended items": len(recommended),
        "avg_ms": elapsed * 1000 / n,
        "prefixes": len(rows),
    }
    for name, values in groups.items():
        result[name] = {
            "Recall@10": float(np.mean([v[0] for v in values])) if values else 0.0,
            "MRR@10": float(np.mean([v[1] for v in values])) if values else 0.0,
            "count": len(values),
        }
    return result
