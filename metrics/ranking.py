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


def arp_metrics(items, train_counts, ks):
    """Mean train interactions per top-K slot and per valid recommendation.

    Slice before dropping invalid slots so lower-ranked items never move up.
    A valid cold item counts in both denominators even when its count is zero.
    """
    result = {}
    for k in ks:
        counts = [train_counts[item] for item in items[:k] if item is not None]
        total = sum(counts)
        result[f"arp@{k}"] = total / k
        result[f"arp_valid@{k}"] = total / len(counts) if counts else math.nan
    return result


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
