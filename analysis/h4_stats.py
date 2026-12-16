"""Paired H4 estimates, with shared user resamples across all groups."""

import numpy as np
import pandas as pd


FEATURES = ("token_length", "mean_branching", "mean_unseen_branching")


def quantile_groups(values, bins):
    """Choose the closest achievable cumulative sizes without splitting ties."""
    levels, counts = np.unique(values, return_counts=True)
    if len(levels) == 1:
        return np.ones(len(values), dtype=int)
    ends = counts.cumsum()[:-1]
    if len(levels) <= bins:
        return 1 + np.searchsorted(levels, values)
    cuts = {np.abs(ends - len(values) * i / bins).argmin() for i in range(1, bins)}
    return 1 + np.searchsorted(levels[sorted(cuts)], values, side="left")


def assign_groups(examples, bins):
    """Fix groups on the observed targets, before examining model outcomes."""
    for feature in FEATURES:
        examples[feature + "_group"] = quantile_groups(examples[feature], bins)
    # Keep cold_test and cold_validation distinct even in the same test split.
    strata = examples["target_group"].to_numpy(dtype=object, copy=True)
    warm = examples["target_group"].eq("warm").to_numpy()
    if warm.any():
        thirds = quantile_groups(examples.loc[warm, "train_count"], 3)
        strata[warm] = [f"warm_{q}" for q in thirds]
    examples["stratum"] = strata


def _means(sums, counts):
    return np.divide(sums, counts, out=np.full_like(sums, np.nan, dtype=float), where=counts > 0)


def _bootstrap(user_ids, delta, cells, samples, seed):
    """Draw users, keeping all their observations and both models together."""
    users, inverse = np.unique(user_ids, return_inverse=True)
    n = len(users)
    rng = np.random.default_rng(seed)
    draws = np.empty((len(cells), samples, delta.shape[1]))
    # Only store user totals for users represented in each cell.
    totals = []
    data = np.column_stack((np.nan_to_num(delta), np.isfinite(delta)))
    for mask in cells:
        ids, local = np.unique(inverse[mask], return_inverse=True)
        sums = np.zeros((len(ids), data.shape[1]))
        np.add.at(sums, local, data[mask])
        totals.append((ids, sums))
    block = min(128, max(1, 2_000_000 // n))
    for start in range(0, samples, block):
        size = min(block, samples - start)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=size)
        for i, (ids, sums) in enumerate(totals):
            values = weights[:, ids].astype(float) @ sums
            draws[i, start:start + size] = _means(*np.hsplit(values, 2))
    return draws


def _interval(draws, enough_users):
    valid = draws[np.isfinite(draws)]
    # A missing side of a contrast is undefined. Avoid intervals conditional
    # on the survival of a rare stratum in a large fraction of resamples.
    if enough_users and len(valid) >= .95 * len(draws):
        low, high = np.percentile(valid, [2.5, 97.5])
    else:
        low = high = np.nan
    return dict(low=low, high=high, valid_draws=len(valid))


def analyze_groups(examples, flower, cflower, *, bins, samples, seed):
    """Return per-group estimates and raw/standardized high-minus-low gaps.

    The three frames have identical row order. ARP_valid uses only examples
    on which both decoders being compared produced at least one valid item.
    """
    assign_groups(examples, bins)
    user = examples["user_id"].to_numpy()
    strata = examples["stratum"].to_numpy()
    labels = [column.split("_", 1) for column in flower]
    a, b = flower.to_numpy(dtype=float), cflower.to_numpy(dtype=float)
    delta = b - a
    groups, contrasts = [], []
    for feature in FEATURES:
        x = examples[feature].to_numpy()
        levels = examples[feature + "_group"].to_numpy()
        last = levels.max()
        masks = [levels == i for i in range(1, last + 1)]
        # Each pair indexes two cells. Users can occur in both cells.
        pairs = {}
        if last > 1:
            for name in sorted(set(strata)):
                lo, hi = masks[0] & (strata == name), masks[last - 1] & (strata == name)
                if lo.any() and hi.any():
                    pairs[name] = (len(masks), len(masks) + 1)
                    masks.extend([lo, hi])
        boot = _bootstrap(user, delta, masks, samples, seed)
        for j, (mode, metric) in enumerate(labels):
            key = dict(feature=feature, mode=mode, metric=metric)
            present = np.isfinite(delta[:, j])
            rows = [mask & present for mask in masks]
            counts = np.array([mask.sum() for mask in rows])
            users = [len(np.unique(user[mask])) for mask in rows]
            means = [delta[mask, j].mean() if mask.any() else np.nan for mask in rows]
            for i in range(last):
                mask = rows[i]
                groups.append(dict(
                    **key, group=i + 1, minimum=x[masks[i]].min(), maximum=x[masks[i]].max(),
                    total_examples=masks[i].sum(), examples=counts[i], users=users[i],
                    changed_pairs=np.count_nonzero(delta[mask, j]),
                    flower=a[mask, j].mean() if mask.any() else np.nan,
                    cflower=b[mask, j].mean() if mask.any() else np.nan,
                    delta=means[i], **_interval(boot[i, :, j], users[i] >= 2),
                ))

            raw = {"all": (0, last - 1)} if last > 1 else {}
            for adjustment, cells in (("none", raw), ("popularity_status", pairs)):
                common = {s: (i, h) for s, (i, h) in cells.items() if counts[i] and counts[h]}
                sizes = [counts[i] + counts[h] for i, h in common.values()]
                total = counts[0] + counts[last - 1] if last > 1 else 0
                point = np.nan
                draws = np.full(samples, np.nan)
                if common:
                    # Fixed pooled distribution of the two extremes on common support.
                    point = np.average([means[h] - means[i] for i, h in common.values()], weights=sizes)
                    draws = np.average([boot[h, :, j] - boot[i, :, j] for i, h in common.values()],
                                       weights=sizes, axis=0)
                enough = all(min(users[i], users[h]) >= 2 for i, h in common.values())
                contrasts.append(dict(
                    **key, adjustment=adjustment, groups=last, strata="|".join(common),
                    examples=sum(sizes), extreme_examples=total,
                    coverage=sum(sizes) / total if total else np.nan,
                    delta=point, **_interval(draws, enough),
                ))
    return pd.DataFrame(groups), pd.DataFrame(contrasts)
