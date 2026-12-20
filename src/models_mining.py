import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

try:
    from prefixspan import PrefixSpan
except Exception:
    PrefixSpan = None


def build_models(sessions, min_support=5, sample_size=50000):
    """Build popularity counts, transition rules and frequent patterns."""
    sessions = sessions[:sample_size]
    popularity = Counter(x for s in sessions for x in s)
    transitions = defaultdict(Counter)
    item_counts = Counter(x for s in sessions for x in s)
    for s in sessions:
        for a, b in zip(s, s[1:]):
            transitions[a][b] += 1
    rules = {}
    rule_stats = {}
    for a, values in transitions.items():
        rules[a] = {}
        rule_stats[a] = {}
        for b, count in values.items():
            if count >= min_support:
                confidence = count / sum(values.values())
                lift = confidence * (sum(item_counts.values()) / item_counts[b])
                rules[a][b] = confidence * lift
                rule_stats[a][b] = {"confidence": confidence, "lift": lift}
    patterns = {}
    if PrefixSpan is not None:
        try:
            miner = PrefixSpan(sessions[:5000])
            miner.maxlen = 3
            mined = miner.frequent(min_support)
            for support, pattern in mined:
                if 1 < len(pattern) <= 3:
                    patterns["|".join(map(str, pattern))] = support
        except Exception:
            pass
    if not patterns:
        for s in sessions:
            for n in (2, 3):
                for i in range(len(s) - n + 1):
                    key = "|".join(map(str, s[i : i + n]))
                    patterns[key] = patterns.get(key, 0) + 1
        patterns = {k: v for k, v in patterns.items() if v >= min_support}
    return popularity, rules, patterns, rule_stats


def score_popularity(popularity, prefix):
    """Score items by their training click counts."""
    return {k: float(v) for k, v in popularity.items()}


def score_rules(rules, popularity, prefix):
    """Score candidates using transitions from the last clicked item."""
    return (
        {k: float(v) for k, v in rules.get(prefix[-1], {}).items()}
        if prefix
        else score_popularity(popularity, prefix)
    )


def score_prefixspan(patterns, popularity, prefix):
    """Match recent clicks against stored patterns, with a popularity fallback."""
    scores = Counter()
    for n in (2, 1):
        if len(prefix) >= n:
            start = "|".join(map(str, prefix[-n:])) + "|"
            for key, value in patterns.items():
                if key.startswith(start):
                    scores[int(key.split("|")[-1])] += value
    return {k: float(v) for k, v in (scores or popularity).items()}


def main():
    root = Path(__file__).resolve().parents[1]
    sessions = [
        list(x) for x in pd.read_parquet(root / "data/for_colab/train.parquet")["items"]
    ]
    popularity, rules, patterns, rule_stats = build_models(sessions)
    os.makedirs(root / "artifacts", exist_ok=True)
    joblib.dump(
        {
            "popularity": popularity,
            "rules": rules,
            "patterns": patterns,
            "rule_stats": rule_stats,
        },
        root / "artifacts/mining_models.joblib",
    )
    print("Produced popularity, transition-rule, and PrefixSpan models")


if __name__ == "__main__":
    main()
