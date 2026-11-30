"""Amazon 2018 tables before constructing history -> next-item examples.

Each category is processed in memory with pandas. JSON records are projected
onto the few required columns; the source archives are never changed.
"""

import csv
import gzip
import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


class EmptyTrainCoreError(ValueError):
    """The configured train k-core contains no interactions."""


def iter_jsonl(path):
    """Read JSON Lines from a plain file or a gzip archive, one record at a time."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def clean_title(title):
    """Decode HTML, remove markup and normalize quotes and whitespace."""
    if not isinstance(title, str):
        return ""
    title = re.sub(r"<[^>]*>", " ", html.unescape(title))
    return " ".join(title.split()).strip(" '\"")


def _read_catalog(path, max_title_words, counts):
    catalog = pd.DataFrame(
        ((row.get("asin"), row.get("title")) for row in iter_jsonl(path)),
        columns=["asin", "title"], dtype=object,
    )
    counts["metadata_rows"] = len(catalog)
    valid_asin = catalog["asin"].map(lambda value: isinstance(value, str) and bool(value.strip()))
    counts["metadata_invalid_asin_rows"] = int((~valid_asin).sum())
    catalog = catalog.loc[valid_asin].copy()
    catalog["title"] = catalog["title"].map(clean_title)
    valid_title = catalog["title"].str.len().ge(2) & catalog["title"].str.split().str.len().le(max_title_words)
    counts["metadata_invalid_title_rows"] = int((~valid_title).sum())
    catalog = catalog.loc[valid_title]

    counts["metadata_duplicate_asin_rows"] = int(catalog["asin"].duplicated().sum())
    title_counts = catalog.groupby("asin")["title"].nunique()
    conflicting = title_counts.index[title_counts > 1]
    counts["metadata_conflicting_asins"] = len(conflicting)
    catalog = catalog.drop_duplicates("asin")
    catalog = catalog.loc[~catalog["asin"].isin(conflicting)]
    ambiguous = catalog["title"].duplicated(keep=False)
    counts["metadata_ambiguous_titles"] = catalog.loc[ambiguous, "title"].nunique()
    counts["metadata_ambiguous_asins"] = int(ambiguous.sum())
    catalog = catalog.loc[~ambiguous].sort_values("asin", ignore_index=True)
    # Sorted ASINs give reproducible IDs; zero is reserved for future padding.
    catalog.insert(0, "item_id", range(1, len(catalog) + 1))
    counts["catalog_items"] = len(catalog)
    return catalog


def _read_reviews(path, catalog, counts):
    # dtype=object preserves JSON types until validation: e.g. 123.0 and True
    # must not silently become valid integer timestamps.
    events = pd.DataFrame(
        ((row.get("reviewerID"), row.get("asin"), row.get("unixReviewTime")) for row in iter_jsonl(path)),
        columns=["reviewerID", "asin", "timestamp"], dtype=object,
    )
    counts["review_rows"] = len(events)
    events["item_id"] = events["asin"].map(catalog.set_index("asin")["item_id"])
    counts["reviews_outside_clean_catalog"] = int(events["item_id"].isna().sum())
    events = events.loc[events["item_id"].notna(), ["reviewerID", "item_id", "timestamp"]]
    valid_time = events["timestamp"].map(lambda value: type(value) is int and value > 0)
    counts["reviews_invalid_timestamp"] = int((~valid_time).sum())
    events = events.loc[valid_time].astype({"item_id": "int64", "timestamp": "int64"})

    # Measure first appearance before user filtering, deduplication or k-core.
    first_seen = events.groupby("item_id")["timestamp"].min()
    catalog["first_seen"] = catalog["item_id"].map(first_seen).astype("Int64")
    valid_user = events["reviewerID"].map(lambda value: isinstance(value, str) and bool(value.strip()))
    counts["reviews_invalid_user"] = int((~valid_user).sum())
    events = events.loc[valid_user].copy()
    user_codes, reviewer_ids = pd.factorize(events["reviewerID"], sort=False)
    events["user_id"] = user_codes + 1
    users = pd.DataFrame({"user_id": range(1, len(reviewer_ids) + 1), "reviewerID": reviewer_ids})
    counts["users"] = len(users)
    counts["reviews_before_deduplication"] = len(events)
    events = events[["user_id", "item_id", "timestamp"]].drop_duplicates()
    events = events.sort_values(["timestamp", "user_id", "item_id"], ignore_index=True)
    counts["clean_interactions"] = len(events)
    counts["duplicate_interactions"] = counts["reviews_before_deduplication"] - len(events)
    return events, users


def _temporal_boundaries(events):
    """Approximate 80/10/10 without splitting a timestamp group."""
    if len(events) < 3:
        raise ValueError("Not enough events for an 80/10/10 split")
    timestamps = events["timestamp"]
    train_end, validation_end = [int(timestamps.iloc[max(0, int(len(events) * fraction) - 1)])
                                 for fraction in (0.8, 0.9)]
    if not train_end < validation_end < timestamps.iloc[-1]:
        raise ValueError("Not enough distinct timestamps for an 80/10/10 split")
    return train_end, validation_end


def _train_core(events, train_end, min_user_interactions, min_item_interactions, counts):
    """Iterative user/item frequency filtering, using the training period only."""
    train = events.loc[events["timestamp"] <= train_end, ["user_id", "item_id"]]
    while True:
        previous_size = len(train)
        user_counts = train["user_id"].value_counts()
        train = train.loc[train["user_id"].isin(user_counts.index[user_counts >= min_user_interactions])]
        item_counts = train["item_id"].value_counts()
        train = train.loc[train["item_id"].isin(item_counts.index[item_counts >= min_item_interactions])]
        if len(train) == previous_size:
            break
    if train.empty:
        raise EmptyTrainCoreError("Train k-core is empty; reduce the minimum interaction counts")
    user_counts = train["user_id"].value_counts()
    item_counts = train["item_id"].value_counts()
    counts["train_users"] = len(user_counts)
    counts["train_items"] = len(item_counts)
    counts["train_interactions"] = len(train)
    return user_counts, item_counts


def _mark_tables(
    events, catalog, users, user_counts, item_counts, train_end, validation_end, counts,
    *, holdout_validation=(), holdout_test=(),
):
    catalog["train_count"] = catalog["item_id"].map(item_counts).fillna(0).astype("int64")
    users["train_count"] = users["user_id"].map(user_counts).fillna(0).astype("int64")
    catalog["item_group"] = "filtered_warm"
    catalog.loc[catalog["train_count"] > 0, "item_group"] = "warm"
    catalog.loc[catalog["first_seen"] > train_end, "item_group"] = "cold_validation"
    catalog.loc[catalog["first_seen"] > validation_end, "item_group"] = "cold_test"
    catalog.loc[catalog["first_seen"].isna(), "item_group"] = "catalog_only"
    if holdout_validation or holdout_test:
        catalog.loc[catalog["item_id"].isin(holdout_validation), "item_group"] = "cold_validation"
        catalog.loc[catalog["item_id"].isin(holdout_test), "item_group"] = "cold_test"

    # Eligibility marks the usable rows in the supplied, possibly held-out log.
    events["split"] = "test"
    events.loc[events["timestamp"] <= validation_end, "split"] = "validation"
    events.loc[events["timestamp"] <= train_end, "split"] = "train"
    cold_items = catalog.loc[catalog["item_group"].isin(("cold_validation", "cold_test")), "item_id"]
    events["eligible"] = (events["user_id"].isin(user_counts.index) &
                          (events["item_id"].isin(item_counts.index) | events["item_id"].isin(cold_items))).astype("int8")
    counts["split_interactions"] = events["split"].value_counts(sort=False).to_dict()
    counts["eligible_interactions"] = events.groupby("split", sort=False)["eligible"].sum().to_dict()
    counts["item_groups"] = catalog["item_group"].value_counts().to_dict()


def preprocess_amazon2018(
    category, raw_dir, output_dir, *,
    min_user_interactions=5, min_item_interactions=5, max_title_words=20,
):
    """Clean one category and save catalog, users, split events and a manifest.

    The split is fixed on the clean log BEFORE train-only k-core. The full
    catalog and log survive filtering; train_count and eligible encode its
    result. Natural cold groups use first observed raw review timestamps.
    No examples, tokenization, rewards, holdout groups or tries are built here.
    A completed category directory is published only after successful export.
    """
    raw_dir, output_dir = Path(raw_dir), Path(output_dir)
    destination = output_dir / category
    if min(min_user_interactions, min_item_interactions, max_title_words) < 1:
        raise ValueError("Frequency and title-length limits must be positive")
    if destination.exists():
        raise FileExistsError(f"{destination} already exists; choose a new output directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [raw_dir / f"{category}.json.gz", raw_dir / f"meta_{category}.json.gz"]
    counts = {}
    catalog = _read_catalog(paths[1], max_title_words, counts)
    print(f"{category}: {len(catalog):,} catalog items; reading reviews", flush=True)
    events, users = _read_reviews(paths[0], catalog, counts)
    train_end, validation_end = _temporal_boundaries(events)
    print(f"{category}: computing train-only k-core", flush=True)
    user_counts, item_counts = _train_core(
        events, train_end, min_user_interactions, min_item_interactions, counts,
    )
    _mark_tables(events, catalog, users, user_counts, item_counts, train_end, validation_end, counts)
    print(f"{category}: exporting tables", flush=True)
    with TemporaryDirectory(prefix=f".{category}-", dir=output_dir) as temporary:
        ready = Path(temporary) / "ready"
        ready.mkdir()
        for name, table in (("catalog", catalog), ("users", users), ("interactions", events)):
            table.to_csv(ready / f"{name}.csv.gz", index=False, lineterminator="\r\n",
                         compression={"method": "gzip", "compresslevel": 1})
        manifest = {
            "category": category,
            "source_files": [{"path": str(path.resolve()), "bytes": path.stat().st_size} for path in paths],
            "parameters": {"min_user_interactions": min_user_interactions,
                           "min_item_interactions": min_item_interactions, "max_title_words": max_title_words},
            "split": {"fractions": [0.8, 0.1, 0.1], "train_end_inclusive": train_end,
                      "validation_end_inclusive": validation_end,
                      "train_end_utc": datetime.fromtimestamp(train_end, timezone.utc).isoformat(),
                      "validation_end_utc": datetime.fromtimestamp(validation_end, timezone.utc).isoformat()},
            "protocol": {"rating_filter": False, "date_window": None,
                         "deduplication_key": ["reviewerID", "asin", "unixReviewTime"],
                         "timestamp_ties": "same split; row order is not a within-timestamp chronology",
                         "catalog": "all items with clean, unambiguous titles, including zero-train items",
                         "eligibility": "train-core users; train-core items or natural cold items",
                         "first_seen": "earliest raw review with a valid timestamp, not item release date",
                         "item_holdout": False, "history_next_examples": False},
            "counts": dict(counts),
        }
        (ready / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        ready.rename(destination)
    return manifest


def iter_interactions(category_dir, *, split=None, eligible_only=True):
    """Load prepared events in time order; default to experiment-eligible events.

    Set eligible_only=False to inspect the full clean log. Within equal
    timestamps the order is deterministic, but it does not imply chronology.
    """
    with gzip.open(Path(category_dir) / "interactions.csv.gz", "rt", encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            eligible = row["eligible"] == "1"
            if (eligible_only and not eligible) or (split is not None and row["split"] != split):
                continue
            yield {"user_id": int(row["user_id"]), "item_id": int(row["item_id"]),
                   "timestamp": int(row["timestamp"]), "split": row["split"], "eligible": eligible}
