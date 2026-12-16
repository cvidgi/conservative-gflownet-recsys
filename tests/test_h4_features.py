from collections import defaultdict
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.h4_features import catalog_features


def _catalog(paths, counts):
    return pd.DataFrame({
        "item_id": range(10, 10 + len(paths)), "train_count": counts,
        "item_group": ["warm" if count else "cold_test" for count in counts],
        "token_ids": [json.dumps(path) for path in paths],
    })


def test_prefix_features_match_explicit_tries():
    # A title can be a prefix of another. The first two share a continuation
    # that is present in train even though one of the items is cold.
    paths = [[2, 4, 9], [2, 4, 5, 9], [2, 9], [2, 6, 9], [3, 5, 9], [3, 7, 9], [0, 9]]
    counts = [0, 5, 1, 0, 0, 0, 2]
    catalog = _catalog(paths, counts).sample(frac=1, random_state=5)
    result = catalog_features(catalog)
    assert result.index.equals(catalog.index)
    assert result.item_id.tolist() == catalog.item_id.tolist()
    full, train = defaultdict(set), defaultdict(set)
    for path, count in zip(paths, counts):
        for i in range(1, len(path)):
            full[tuple(path[:i])].add(path[i])
            if count > 0:
                train[tuple(path[:i])].add(path[i])
    for i, path in enumerate(paths):
        prefixes = [tuple(path[:j]) for j in range(1, len(path))]
        expected = sum(len(full[p]) for p in prefixes) / len(prefixes)
        unseen = sum(len(full[p] - train[p]) for p in prefixes) / len(prefixes)
        row = result.loc[i]
        assert row.token_length == len(path)
        assert row.mean_branching == expected
        assert row.mean_unseen_branching == unseen


@pytest.mark.parametrize("count", [0, 8])
def test_singleton_catalog_excludes_root(count):
    row = catalog_features(_catalog([[12, 13, 9]], [count])).iloc[0]
    assert row.mean_branching == 1
    assert row.mean_unseen_branching == (1 if count == 0 else 0)


@pytest.mark.parametrize("column, value, message", [
    ("item_id", 10, "unique"), ("train_count", -1, "train_count"),
    ("train_count", 1.5, "train_count"), ("token_ids", "[3, 9]", "unique"),
    ("token_ids", "[3, 0]", "EOS"), ("token_ids", "[3, 9, 9]", "EOS"),
    ("token_ids", "[9]", "token_ids"), ("token_ids", "[true, 9]", "token_ids"),
    ("token_ids", "[-5, 9]", "token_ids"), ("token_ids", "broken", "JSON"),
])
def test_invalid_catalog(column, value, message):
    catalog = _catalog([[3, 9], [2, 4, 9]], [1, 0])
    catalog[column] = [catalog[column].iloc[0], value]
    with pytest.raises(ValueError, match=message):
        catalog_features(catalog)
