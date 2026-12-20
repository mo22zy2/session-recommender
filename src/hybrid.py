"""Normalize and blend recommendation scores."""
import numpy as np
import torch

from evaluate import make_prefixes


def normalize(scores):
    if not scores:
        return {}
    low = min(scores.values())
    high = max(scores.values())
    return {
        item: (score - low) / (high - low) if high > low else 0.0
        for item, score in scores.items()
    }


def blend(*parts):
    result = {}
    for part in parts:
        for item, score in normalize(part).items():
            result[item] = result.get(item, 0.0) + score / len(parts)
    return result


def weighted_blend(first, second, alpha):
    first, second = normalize(first), normalize(second)
    return {
        item: alpha * first.get(item, 0) + (1 - alpha) * second.get(item, 0)
        for item in first.keys() | second.keys()
    }


def gru_scores(model, prefix, n_items):
    inputs = torch.tensor([prefix[-30:]], dtype=torch.long)
    with torch.no_grad():
        logits = model(inputs)[0].tolist()
    return {item: logits[item] for item in range(1, n_items + 1)}


def choose_alpha(gru_fn, knn_fn, val_sessions, n_items):
    """Select the GRU weight on validation prefixes only."""
    alphas = np.linspace(0, 1, 11)
    hits = np.zeros(len(alphas), dtype=int)
    rows = make_prefixes(val_sessions)
    print(f"Selecting hybrid weight on {len(rows)} validation prefixes", flush=True)
    for prefix, target in rows:
        if not 1 <= target <= n_items or target in prefix:
            continue
        first = normalize(gru_fn(prefix))
        second = normalize(knn_fn(prefix))
        # GRU scores every known item, so no popularity fill is needed here.
        items = sorted((first.keys() | second.keys()) - set(prefix))
        if target not in items:
            continue
        a = np.fromiter((first.get(i, 0) for i in items), dtype=float)
        b = np.fromiter((second.get(i, 0) for i in items), dtype=float)
        scores = alphas[:, None] * a + (1 - alphas[:, None]) * b
        position = items.index(target)
        target_scores = scores[:, position, None]
        ranks = 1 + (scores > target_scores).sum(axis=1)
        ranks += ((scores == target_scores) & (np.arange(len(items)) < position)).sum(axis=1)
        hits += ranks <= 10
    return float(alphas[int(hits.argmax())])
