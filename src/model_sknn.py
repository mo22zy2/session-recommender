import os
from collections import Counter
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags


def build_sknn(sessions):
    """Compute item cosine similarities from a sparse session-item matrix."""
    items = sorted(set(x for s in sessions for x in s))
    index = {x: i for i, x in enumerate(items)}
    rows = []
    cols = []
    for r, s in enumerate(sessions):
        for x in set(s):
            rows.append(r)
            cols.append(index[x])
    matrix = csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(len(sessions), len(items)),
    )
    norms = np.sqrt(np.asarray(matrix.sum(axis=0)).ravel())
    normalized = matrix @ diags(1 / np.maximum(norms, 1e-12))
    sim = (normalized.T @ normalized).tocsr()
    return {"items": items, "index": index, "similarity": sim}


def score_sknn(model, prefix):
    """Combine similarities from the three most recent clicks."""
    scores = Counter()
    weights = [1.0, 0.7, 0.4]
    for item, weight in zip(prefix[-3:][::-1], weights):
        if item not in model["index"]:
            continue
        row = model["similarity"].getrow(model["index"][item])
        for column, value in zip(row.indices, row.data):
            scores[model["items"][column]] += weight * float(value)
    return dict(scores)


def main():
    root = Path(__file__).resolve().parents[1]
    sessions = [
        list(x) for x in pd.read_parquet(root / "data/for_colab/train.parquet")["items"]
    ]
    os.makedirs(root / "artifacts", exist_ok=True)
    joblib.dump(build_sknn(sessions), root / "artifacts/sknn.joblib")
    print("Produced Session-KNN item cosine model")


if __name__ == "__main__":
    main()
