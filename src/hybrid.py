import numpy as np
import torch


def normalize(scores):
    """Scale a score dictionary to the range 0–1."""
    if not scores:
        return {}
    values = np.array(list(scores.values()), dtype=float)
    lo, hi = values.min(), values.max()
    return {k: (v - lo) / (hi - lo) if hi > lo else 0.0 for k, v in scores.items()}


def blend(*parts):
    """Average normalized scores from the supplied models."""
    out = {}
    n = len(parts)
    for part in parts:
        for k, v in normalize(part).items():
            out[k] = out.get(k, 0.0) + v / n
    return out


def weighted_blend(first, second, alpha):
    """Combine two normalized score dictionaries using alpha as the first weight."""
    first = normalize(first)
    second = normalize(second)
    return {
        item: alpha * first.get(item, 0) + (1 - alpha) * second.get(item, 0)
        for item in first.keys() | second.keys()
    }


def gru_scores(model, prefix, n_items):
    """Run the trained GRU on the latest 30 clicks."""
    values = torch.tensor([prefix[-30:]], dtype=torch.long)
    with torch.no_grad():
        logits = model(values)[0].tolist()
    return {i: logits[i] for i in range(1, n_items + 1)}


def choose_alpha(predictors, val_sessions):
    """Select the GRU weight with the most validation top-ten hits."""
    from evaluate import make_prefixes

    alphas = np.linspace(0, 1, 11)
    hits = np.zeros(len(alphas), dtype=int)
    rows = make_prefixes(val_sessions)
    print(f"Selecting hybrid weight on {len(rows)} validation prefixes", flush=True)
    for row_number, (prefix, target) in enumerate(rows, 1):
        neural = predictors["gru"](prefix)
        neighbors = predictors["sknn"](prefix)
        # Score the same candidates once for all eleven weights.
        items = sorted((neural.keys() | neighbors.keys()) - set(prefix))
        if target in items:
            positions = {item: i for i, item in enumerate(items)}
            first = normalize(neural)
            second = normalize(neighbors)
            a = np.fromiter((first.get(item, 0) for item in items), dtype=float)
            b = np.fromiter((second.get(item, 0) for item in items), dtype=float)
            scores = alphas[:, None] * a + (1 - alphas[:, None]) * b
            target_pos = positions[target]
            target_scores = scores[:, target_pos, None]
            # Match ascending item IDs when scores tie.
            ranks = 1 + (scores > target_scores).sum(axis=1)
            ranks += (
                (scores == target_scores) & (np.arange(len(items)) < target_pos)
            ).sum(axis=1)
            hits += ranks <= 10
        if row_number % 1000 == 0:
            print(f"Hybrid validation {row_number}/{len(rows)}", flush=True)
    return float(alphas[int(hits.argmax())])


if __name__ == "__main__":
    print("hybrid.py provides score blending and alpha selection")
