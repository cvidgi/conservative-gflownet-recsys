"""Derive a cold-item dataset from prepared Amazon 2018 tables."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .amazon2018 import _mark_tables, _train_core
from .cold_holdout import select_item_holdout
from .examples import build_examples


def _target_stats(targets, cold_items):
    cold_targets = targets[targets.isin(cold_items)]
    target_items, n_cold_items = targets.nunique(), cold_targets.nunique()
    return {
        "target_items": int(target_items), "cold_items": int(n_cold_items),
        "item_fraction": n_cold_items / target_items if target_items else 0.0,
        "target_examples": len(targets), "cold_examples": len(cold_targets),
        "example_fraction": len(cold_targets) / len(targets) if len(targets) else 0.0,
    }


def _evaluation_stats(events, validation_cold, test_cold):
    return {
        "validation": _target_stats(events.loc[events["split"].eq("validation"), "item_id"], validation_cold),
        "test": _target_stats(events.loc[events["split"].eq("test"), "item_id"], test_cold),
    }


def build_cold_holdout(
    category_dir, output_dir, *, validation_fraction=0.0, test_fraction=0.0, seed=0, history_length=10,
):
    """Publish prepared tables and examples with minimum cold target-item shares.

    Fractions count distinct target IDs in each split, including natural cold.
    Validation holdout drops train rows. Test holdout drops train and validation
    rows. Temporal boundaries and the full catalog are inherited from the source.
    """
    source, destination = Path(category_dir), Path(output_dir)
    if destination.exists():
        raise FileExistsError(f"{destination} already exists; choose a new output directory")
    if history_length < 1:
        raise ValueError("history_length must be positive")

    paths = [source / name for name in ("manifest.json", "catalog.csv.gz", "users.csv.gz", "interactions.csv.gz")]
    manifest_path, catalog_path, users_path, events_path = paths
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["protocol"]["item_holdout"]:
        raise ValueError("Build the holdout from the prepared category before item holdout")
    train_end = manifest["split"]["train_end_inclusive"]
    validation_end = manifest["split"]["validation_end_inclusive"]
    minimums = (
        manifest["parameters"]["min_user_interactions"], manifest["parameters"]["min_item_interactions"],
    )

    catalog = pd.read_csv(catalog_path, dtype={"asin": str, "title": str, "first_seen": "Int64"},
                          keep_default_na=False, na_values={"first_seen": [""]})
    users = pd.read_csv(users_path, dtype={"reviewerID": str}, keep_default_na=False)
    events = pd.read_csv(events_path, dtype={"split": "category", "eligible": "int8"})
    train_rows = events["split"].eq("train")
    validation_rows = events["split"].eq("validation")
    already_eligible = events["eligible"].eq(1)
    # Deleting train edges can only shrink the original k-core. Starting from
    # those edges avoids rescanning rows that cannot become eligible again.
    train = events.loc[train_rows & already_eligible, ["user_id", "item_id", "timestamp"]]
    future = events.loc[~train_rows & already_eligible, ["user_id", "item_id", "split"]]

    warm = set(catalog.loc[catalog["train_count"].gt(0), "item_id"])
    natural_validation = set(catalog.loc[catalog["item_group"].eq("cold_validation"), "item_id"])
    natural_test = set(catalog.loc[catalog["item_group"].eq("cold_test"), "item_id"])
    validation_candidates = warm.intersection(future.loc[future["split"].eq("validation"), "item_id"])
    test_candidates = warm.intersection(future.loc[future["split"].eq("test"), "item_id"])
    validation_seen = set(events.loc[validation_rows, "item_id"])
    baseline = _evaluation_stats(future, natural_validation, natural_test)

    def train_core(validation_items, test_items, counts):
        retained = train.loc[~train["item_id"].isin(validation_items | test_items)]
        return _train_core(retained, train_end, *minimums, counts)

    def measure(validation_items, test_items):
        user_counts, item_counts = train_core(validation_items, test_items, {})
        validation_cold = natural_validation | validation_items
        test_cold = natural_test | test_items
        allowed = set(item_counts.index) | validation_cold | test_cold
        eligible = future.loc[future["user_id"].isin(user_counts.index) & future["item_id"].isin(allowed)]
        eligible = eligible.loc[~(eligible["split"].eq("validation") & eligible["item_id"].isin(test_items))]
        return _evaluation_stats(eligible, validation_cold, test_cold)

    validation_items, test_items = select_item_holdout(
        validation_candidates, test_candidates, validation_seen,
        validation_fraction=validation_fraction, test_fraction=test_fraction, seed=seed, measure=measure,
    )
    hidden = validation_items | test_items
    remove_from_train = train_rows & events["item_id"].isin(hidden)
    remove_from_validation = validation_rows & events["item_id"].isin(test_items)
    events = events.loc[~(remove_from_train | remove_from_validation)].copy()
    counts = dict(manifest["counts"], clean_interactions=len(events))
    user_counts, item_counts = train_core(validation_items, test_items, counts)
    _mark_tables(
        events, catalog, users, user_counts, item_counts, train_end, validation_end, counts,
        holdout_validation=validation_items, holdout_test=test_items,
    )
    catalog["cold_source"] = ""
    catalog.loc[catalog["item_id"].isin(natural_validation | natural_test), "cold_source"] = "natural"
    catalog.loc[catalog["item_id"].isin(hidden), "cold_source"] = "holdout"
    achieved = _evaluation_stats(events.loc[events["eligible"].eq(1)], natural_validation | validation_items,
                                 natural_test | test_items)

    manifest["source_files"] = [{"path": str(path.resolve()), "bytes": path.stat().st_size} for path in paths]
    manifest["protocol"].update(
        item_holdout=True, history_next_examples=True,
        eligibility="train-core users; train-core items or natural/held-out cold items",
    )
    manifest["counts"] = counts
    manifest["holdout"] = {
        "seed": seed, "target_fraction": {"validation": validation_fraction, "test": test_fraction},
        "baseline": baseline, "achieved": achieved,
        "item_ids": {"validation": sorted(validation_items), "test": sorted(test_items)},
        "removed_interactions": {"train": int(remove_from_train.sum()),
                                 "validation": int(remove_from_validation.sum())},
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temporary:
        ready = Path(temporary) / "ready"
        ready.mkdir()
        for name, table in (("catalog", catalog), ("users", users), ("interactions", events)):
            table.to_csv(ready / f"{name}.csv.gz", index=False, lineterminator="\r\n",
                         compression={"method": "gzip", "compresslevel": 1})
        example_manifest = build_examples(ready, history_length=history_length)
        for split, stats in achieved.items():
            if example_manifest["counts"][split] != stats["target_examples"]:
                raise RuntimeError(f"Holdout counts differ from the generated {split} examples")
        example_manifest["category"] = manifest["category"]
        for entry in example_manifest["source_files"]:
            entry["path"] = str(destination.resolve() / Path(entry["path"]).name)
        (ready / "examples/manifest.json").write_text(json.dumps(example_manifest, indent=2) + "\n", encoding="utf-8")
        (ready / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        ready.rename(destination)
    return manifest
