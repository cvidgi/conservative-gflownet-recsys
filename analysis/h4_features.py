"""Compute H4 item features from the evaluation catalog without loading the model."""

from collections import defaultdict
import json

import pandas as pd


def _token_paths(catalog):
    paths = []
    eos = None
    for item, raw in zip(catalog["item_id"], catalog["token_ids"]):
        try:
            path = json.loads(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid token_ids JSON for item {item}") from exc
        if (not isinstance(path, list) or len(path) < 2
                or any(type(token) is not int or token < 0 for token in path)):
            raise ValueError(f"Expected nonnegative integer token_ids for a title and EOS on item {item}")
        if eos is None:
            eos = path[-1]
        if path[-1] != eos or eos in path[:-1]:
            raise ValueError(f"Expected the same EOS exactly once at the end of each title (item {item})")
        paths.append(tuple(path))
    if len(set(paths)) != len(paths):
        raise ValueError("Catalog token paths must be unique")
    return paths


def catalog_features(catalog: pd.DataFrame) -> pd.DataFrame:
    """Average continuation counts over nonempty prefixes up to and including the title.

    EOS is a possible continuation and counts toward token_length. A continuation
    is unseen when every catalog path through that edge has zero train_count.
    """
    columns = ["item_id", "train_count", "item_group"]
    missing = set(columns + ["token_ids"]) - set(catalog)
    if missing:
        raise ValueError(f"Missing catalog columns: {sorted(missing)}")
    if catalog.empty:
        raise ValueError("Empty token catalog")
    for name in ("item_id", "train_count"):
        values = catalog[name]
        if not pd.api.types.is_integer_dtype(values) or values.isna().any() or values.lt(0).any():
            raise ValueError(f"Catalog {name} must contain nonnegative integers")
    if not catalog["item_id"].is_unique:
        raise ValueError("Catalog item_id must be unique")

    paths = _token_paths(catalog)
    warm = catalog["train_count"].gt(0).tolist()
    branching = [0.] * len(paths)
    unseen = [0.] * len(paths)
    # Each group shares a prefix. Partition it by the next token, carrying
    # both running sums down the trie without storing a node per prefix.
    pending = [(range(len(paths)), 0, 0, 0)]
    while pending:
        rows, depth, degree_sum, unseen_sum = pending.pop()
        if len(rows) == 1:
            i = rows[0]
            # A unique suffix has one choice at each remaining step. Skip the
            # root even when the entire catalog has only one item.
            remaining = len(paths[i]) - max(depth, 1)
            prefixes = len(paths[i]) - 1
            branching[i] = (degree_sum + remaining) / prefixes
            unseen[i] = (unseen_sum + (0 if warm[i] else remaining)) / prefixes
            continue
        children = defaultdict(list)
        for i in rows:
            children[paths[i][depth]].append(i)
        if depth:
            degree_sum += len(children)
            unseen_sum += sum(not any(warm[i] for i in child) for child in children.values())
        pending.extend((child, depth + 1, degree_sum, unseen_sum) for child in children.values())

    result = catalog[columns].copy()
    result["token_length"] = [len(path) for path in paths]
    result["mean_branching"] = branching
    result["mean_unseen_branching"] = unseen
    return result
