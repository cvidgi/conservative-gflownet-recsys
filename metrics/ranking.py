import math

import numpy as np


def list_rank(items, target):
    return items.index(target) + 1 if target in items else None


def rank_metrics(rank, ks):
    hits = {k: rank is not None and rank <= k for k in ks}
    return {
        **{f"ndcg@{k}": 1 / math.log2(rank + 1) if hits[k] else 0.0 for k in ks},
        **{f"hr@{k}": float(hits[k]) for k in ks},
    }


def user_bootstrap(values, users, *, samples=1000, seed=0):
    values = np.asarray(values, dtype=float)
    _, inverse = np.unique(np.asarray(users), return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse)
    weights = np.random.default_rng(seed).multinomial(
        len(sums), np.full(len(sums), 1 / len(sums)), size=samples,
    )
    low, high = np.percentile(weights @ sums / (weights @ counts), [2.5, 97.5])
    return float(sums.sum() / counts.sum()), float(low), float(high)
