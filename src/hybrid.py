"""Validation-only selection of the GRU / Session-KNN blend."""
import numpy as np
import torch

from evaluate import catalog_scores


def normalize(scores, n_items):
    values = catalog_scores(scores, n_items)
    lo, hi = values.min(), values.max()
    return (values - lo) / (hi - lo) if hi > lo else np.zeros_like(values)


def weighted_blend(first, second, alpha, n_items):
    return alpha * normalize(first, n_items) + (1 - alpha) * normalize(second, n_items)


def gru_scores(model, prefix, n_items):
    values = torch.tensor([prefix[-30:]], dtype=torch.long)
    with torch.inference_mode():
        return model(values)[0, 1:n_items + 1].cpu().numpy()


def choose_alpha(gru_fn, sknn_fn, rows, n_items):
    alphas = np.linspace(0, 1, 11, dtype=np.float32)
    hits = np.zeros(len(alphas), dtype=np.int64)
    for prefix, target in rows:
        if not 1 <= target <= n_items or target in prefix:
            continue
        first = normalize(gru_fn(prefix), n_items)
        second = normalize(sknn_fn(prefix), n_items)
        scores = alphas[:, None] * first + (1 - alphas[:, None]) * second
        for item in set(prefix):
            if 1 <= item <= n_items:
                scores[:, item - 1] = -np.inf
        target_scores = scores[:, target - 1, None]
        ranks = 1 + (scores > target_scores).sum(axis=1)
        ranks += (scores[:, :target - 1] == target_scores).sum(axis=1)
        hits += ranks <= 10
    # Prefer the simpler KNN blend when validation recall ties.
    best = int(hits.argmax())
    return float(best / 10), {f"{i / 10:.1f}": int(h) / max(1, len(rows)) for i, h in enumerate(hits)}
