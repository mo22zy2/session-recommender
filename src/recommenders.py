#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Recommender implementations behind one common interface.

Every model implements:
    fit(sessions)                 sessions: list of item-id lists
    recommend(prefix, k=10)       -> list of k item ids, best first

Included here (all run on CPU, no torch needed):
    PopularityRecommender   most clicked items
    MarkovRecommender       1st-order item transitions with popularity backoff
    PrefixSpanRecommender   sequential pattern mining (prefixspan) + next-item
                            statistics with suffix matching and backoff

The deep-learning model (SR-SAN) is trained in ``notebooks/colab_sr_san.ipynb``
and its exported predictions are merged by ``src/evaluate.py``.
"""
from collections import Counter, defaultdict


class BaseRecommender:
    name = "base"

    def fit(self, sessions):
        raise NotImplementedError

    def recommend(self, prefix, k=10):
        raise NotImplementedError


class PopularityRecommender(BaseRecommender):
    name = "popularity"

    def __init__(self, max_k=50):
        self.max_k = max_k

    def fit(self, sessions):
        counter = Counter()
        for seq in sessions:
            counter.update(seq)
        self.top = [item for item, _ in counter.most_common(self.max_k)]
        self.freq = counter
        return self

    def recommend(self, prefix, k=10):
        return self.top[:k]


class MarkovRecommender(BaseRecommender):
    """First-order Markov chain: P(next | last item), backoff to popularity."""

    name = "markov"

    def fit(self, sessions):
        self.trans = defaultdict(Counter)
        for seq in sessions:
            for a, b in zip(seq, seq[1:]):
                self.trans[a][b] += 1
        self.pop = PopularityRecommender().fit(sessions)
        return self

    def recommend(self, prefix, k=10):
        ranked = []
        if prefix:
            last = prefix[-1]
            ranked = [item for item, _ in self.trans.get(last, Counter()).most_common(k)]
        if len(ranked) < k:
            for item in self.pop.top:
                if item not in ranked:
                    ranked.append(item)
                if len(ranked) >= k:
                    break
        return ranked[:k]


class PrefixSpanRecommender(BaseRecommender):
    """Sequential pattern mining.

    1. Mine frequent sequential patterns from training sessions (PrefixSpan).
    2. For each pattern, count which items follow it in the training data.
    3. At prediction time, match the longest suffixes of the session against the
       mined patterns, score candidates by weighted support, back off to
       popularity when nothing matches.
    """

    name = "prefixspan"

    def __init__(self, min_support=30, max_len=4, min_count=5):
        self.min_support = min_support
        self.max_len = max_len
        self.min_count = min_count

    def fit(self, sessions, verbose=True):
        from prefixspan import PrefixSpan  # light dependency

        ps = PrefixSpan([[int(i) for i in seq] for seq in sessions])
        ps.minlen = 1
        ps.maxlen = self.max_len
        patterns = ps.frequent(self.min_support)
        if verbose:
            print(f"prefixspan: {len(patterns):,} patterns with support >= {self.min_support}")

        trie = {}
        for (support, pattern) in patterns:
            node = trie
            for item in pattern:
                node = node.setdefault(item, {})
            node["_support"] = support
        self.trie = trie
        self.patterns = [tuple(p) for _, p in patterns]

        # next-item counts per pattern: walk every suffix of every session
        counts = defaultdict(Counter)
        for seq in sessions:
            n = len(seq)
            for start in range(n - 1):
                node = trie
                for pos in range(start, n):
                    node = node.get(seq[pos])
                    if node is None:
                        break
                    if "_support" in node and pos + 1 < n:
                        counts[tuple(seq[start:pos + 1])][seq[pos + 1]] += 1
        self.next_counts = {p: c for p, c in counts.items() if sum(c.values()) >= self.min_count}
        self.pop = PopularityRecommender().fit(sessions)
        if verbose:
            print(f"prefixspan: {len(self.next_counts):,} patterns usable for prediction")
        return self

    def recommend(self, prefix, k=10):
        scores = Counter()
        max_l = min(len(prefix), self.max_len)
        for L in range(max_l, 0, -1):
            pattern = tuple(prefix[-L:])
            counts = self.next_counts.get(pattern)
            if not counts:
                continue
            total = sum(counts.values())
            for item, c in counts.items():
                scores[item] += L * c / total  # longer match -> higher weight
        ranked = [item for item, _ in scores.most_common(k)]
        if len(ranked) < k:
            for item in self.pop.top:
                if item not in ranked:
                    ranked.append(item)
                if len(ranked) >= k:
                    break
        return ranked[:k]


def build_all(train_sessions, mining_sessions=None, mining_kwargs=None, verbose=True):
    """Fit the three CPU models. mining_sessions limits PrefixSpan cost."""
    pop = PopularityRecommender().fit(train_sessions)
    markov = MarkovRecommender().fit(train_sessions)
    ps = PrefixSpanRecommender(**(mining_kwargs or {}))
    ps.fit(mining_sessions if mining_sessions is not None else train_sessions,
           verbose=verbose)
    return {"popularity": pop, "markov": markov, "prefixspan": ps}
