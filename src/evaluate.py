#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate every method on the same test sessions and build the comparison table.

Metrics (single relevant next item per session):
    HR@k     hit rate = share of sessions whose target is in the top-k
    P@k      HR@k / k (precision with one relevant item)
    MRR@k    mean reciprocal rank of the target
    NDCG@k   mean 1/log2(rank+1) of the target
    coverage share of catalogue items ever recommended

The deep-learning predictions come from ``notebooks/colab_sr_san.ipynb``
(``data/processed/dl_predictions.pkl``); if the file is missing the comparison
simply runs without the DL row.

Outputs:
    reports/results.csv            aggregate metrics per method
    reports/results.json           same + metadata
    data/processed/recommendations.pkl   per-session top-k for the Streamlit app
"""
import argparse
import json
import os
import pickle
import time

import numpy as np
import pandas as pd

from recommenders import build_all

KS = (10, 20)


def hit_metrics(topk, target, k):
    """Return (hit, reciprocal_rank, ndcg) for one sample."""
    topk = list(topk[:k])
    if target not in topk:
        return 0.0, 0.0, 0.0
    rank = topk.index(target) + 1
    return 1.0, 1.0 / rank, 1.0 / np.log2(rank + 1)


def evaluate_model(model, sessions, ks=KS):
    out = {f"HR@{k}": [] for k in ks}
    out.update({f"MRR@{k}": [] for k in ks})
    out.update({f"NDCG@{k}": [] for k in ks})
    recs = {}
    recommended_items = {k: set() for k in ks}
    t0 = time.time()
    for sid, items in sessions:
        if len(items) < 2:
            continue
        prefix, target = items[:-1], items[-1]
        top = model.recommend(prefix, k=max(ks))
        recs[int(sid)] = top
        for k in ks:
            hit, rr, ndcg = hit_metrics(top, target, k)
            out[f"HR@{k}"].append(hit)
            out[f"MRR@{k}"].append(rr)
            out[f"NDCG@{k}"].append(ndcg)
            recommended_items[k].update(top[:k])
    row = {m: float(np.mean(v)) for m, v in out.items()}
    for k in ks:
        row[f"P@{k}"] = row[f"HR@{k}"] / k
        row[f"coverage@{k}"] = len(recommended_items[k])
    row["sessions"] = len(out[f"HR@{KS[0]}"])
    row["seconds"] = round(time.time() - t0, 1)
    return row, recs


def evaluate_dl(path, ks=KS):
    """Metrics for the exported SR-SAN predictions (per expanded test sample)."""
    with open(path, "rb") as f:
        dl = pickle.load(f)
    targets = dl["per_sample"]["targets"]
    top20 = dl["per_sample"]["top20"]
    out = {f"HR@{k}": [] for k in ks}
    out.update({f"MRR@{k}": [] for k in ks})
    out.update({f"NDCG@{k}": [] for k in ks})
    recommended_items = {k: set() for k in ks}
    for target, top in zip(targets, top20):
        # the model scores against embedding.weight[1:], so index j == item j+1
        top = [int(i) + 1 for i in top]
        for k in ks:
            hit, rr, ndcg = hit_metrics(top, target, k)
            out[f"HR@{k}"].append(hit)
            out[f"MRR@{k}"].append(rr)
            out[f"NDCG@{k}"].append(ndcg)
            recommended_items[k].update(top[:k])
    row = {m: float(np.mean(v)) for m, v in out.items()}
    for k in ks:
        row[f"P@{k}"] = row[f"HR@{k}"] / k
        row[f"coverage@{k}"] = len(recommended_items[k])
    row["sessions"] = len(targets)
    row["seconds"] = None
    return row, dl.get("per_session", {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--mining-frac", type=float, default=1 / 16,
                    help="fraction of train sessions used to fit PrefixSpan")
    ap.add_argument("--min-support", type=int, default=20)
    ap.add_argument("--max-len", type=int, default=5)
    ap.add_argument("--min-next-count", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.reports, exist_ok=True)

    print("loading sessions ...")
    train = pd.read_pickle(os.path.join(args.processed, "sessions_train.pkl"))
    test = pd.read_pickle(os.path.join(args.processed, "sessions_test.pkl"))
    n_items = int(pd.read_csv(os.path.join(args.processed, "item_index.csv"))["item"].max())
    print(f"train sessions {len(train):,} | test sessions {len(test):,} | items {n_items:,}")

    train_seqs = train["items"].tolist()
    test_seqs = list(zip(test["session_id"].values, test["items"].values))

    rng = np.random.default_rng(args.seed)
    n_mine = max(1, int(len(train_seqs) * args.mining_frac))
    mining_idx = rng.choice(len(train_seqs), size=n_mine, replace=False)
    mining_seqs = [train_seqs[i] for i in mining_idx]
    print(f"fitting CPU models (PrefixSpan on {n_mine:,} sessions) ...")

    models = build_all(train_seqs, mining_sessions=mining_seqs,
                       mining_kwargs={"min_support": args.min_support,
                                      "max_len": args.max_len,
                                      "min_count": args.min_next_count})
    rows, all_recs = [], {}
    for name, model in models.items():
        print(f"evaluating {name} ...")
        row, recs = evaluate_model(model, test_seqs)
        row["method"] = name
        rows.append(row)
        all_recs[name] = recs

    dl_path = os.path.join(args.processed, "dl_predictions.pkl")
    if os.path.exists(dl_path):
        print("merging SR-SAN predictions ...")
        row, recs = evaluate_dl(dl_path)
        row["method"] = "sr_san"
        rows.append(row)
        all_recs["sr_san"] = recs
    else:
        print("no dl_predictions.pkl - SR-SAN row skipped "
              "(run notebooks/colab_sr_san.ipynb and drop the file in data/processed/)")

    results = pd.DataFrame(rows).set_index("method")
    cols = ["HR@10", "P@10", "MRR@10", "NDCG@10", "HR@20", "MRR@20",
            "coverage@10", "sessions", "seconds"]
    results = results[cols].sort_values("MRR@10", ascending=False)
    print("\n" + results.to_string())
    results.to_csv(os.path.join(args.reports, "results.csv"))
    with open(os.path.join(args.reports, "results.json"), "w") as f:
        json.dump({"results": results.reset_index().to_dict(orient="records"),
                   "n_items": n_items,
                   "prefixspan": {"mining_sessions": n_mine,
                                  "min_support": args.min_support,
                                  "max_len": args.max_len}},
                  f, indent=2)
    with open(os.path.join(args.processed, "recommendations.pkl"), "wb") as f:
        pickle.dump(all_recs, f)
    print(f"\nwrote {args.reports}/results.csv and {args.processed}/recommendations.pkl")


if __name__ == "__main__":
    main()
