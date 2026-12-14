#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build an SR-SAN train split from an arbitrary fraction of train sessions.

The data pipeline writes data/processed/train_1_64.txt (the paper setting).
Training the DL model on more sessions is the cheapest way to improve it:

    python src/make_dl_split.py --frac 1/16
    -> data/processed/train_1_16.txt

Then upload that file to Colab renamed as train.txt (see
notebooks/colab_sr_san.ipynb).
"""
import argparse
import os
import pickle
from fractions import Fraction

import numpy as np
import pandas as pd


def expand(seqs):
    """All (prefix, next-item) pairs, mirroring the pipeline and the paper."""
    X, Y = [], []
    for seq in seqs:
        for i in range(1, len(seq)):
            X.append(list(seq[:-i]))
            Y.append(seq[-i])
    return X, Y


def fraction(value):
    """Accept '1/16' or '0.0625'."""
    return float(Fraction(value))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=fraction, default=1 / 16,
                    help="fraction of train sessions to keep, e.g. 1/16 or 0.0625")
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    sessions = pd.read_pickle(os.path.join(args.processed, "sessions_train.pkl"))
    n = max(1, int(len(sessions) * args.frac))
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(sessions), size=n, replace=False)
    seqs = sessions["items"].iloc[idx].tolist()

    X, Y = expand(seqs)
    fr = Fraction(args.frac).limit_denominator()
    out = os.path.join(args.processed, f"train_{fr.numerator}_{fr.denominator}.txt")
    with open(out, "wb") as f:
        pickle.dump((X, Y), f)
    print(f"{args.frac} -> {n:,} sessions, {len(X):,} samples -> {out}")


if __name__ == "__main__":
    main()
