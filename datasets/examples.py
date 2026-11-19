"""Build history-to-next-item examples from prepared Amazon event tables."""

from collections import deque
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .amazon2018 import iter_jsonl


def build_examples(category_dir, output_dir=None, *, history_length=10):
    """Write eligible targets with strictly earlier, warm-only rolling histories.

    Histories may include earlier validation/test events, but never cold items
    or events at the target timestamp. Repeated items are retained. The output
    folder is published atomically and must not already exist.
    """
    category_dir = Path(category_dir)
    destination = Path(output_dir) if output_dir is not None else category_dir / "examples"
    if history_length < 1:
        raise ValueError("history_length must be positive")
    if destination.exists():
        raise FileExistsError(f"{destination} already exists; choose a new output directory")

    catalog_path = category_dir / "catalog.csv.gz"
    events_path = category_dir / "interactions.csv.gz"
    catalog = pd.read_csv(catalog_path, usecols=["item_id", "train_count"])
    warm_items = set(catalog.loc[catalog["train_count"] > 0, "item_id"])
    events = pd.read_csv(
        events_path,
        usecols=["user_id", "item_id", "timestamp", "split", "eligible"],
        dtype={"user_id": "int64", "item_id": "int64", "timestamp": "int64",
               "split": "category", "eligible": "int8"},
    )
    events = events.loc[events["eligible"] == 1].sort_values(
        ["timestamp", "user_id", "item_id"], ignore_index=True,
    )
    events["warm"] = events["item_id"].isin(warm_items)

    splits = ("train", "validation", "test")
    counts = dict.fromkeys(splits, 0)
    skipped = dict.fromkeys(splits, 0)
    histories = {}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temporary:
        ready = Path(temporary) / "ready"
        ready.mkdir()
        with ExitStack() as stack:
            outputs = {
                split: stack.enter_context(gzip.open(
                    ready / f"{split}.jsonl.gz", "wt", encoding="utf-8", compresslevel=1,
                )) for split in splits
            }
            for _, block in events.groupby("timestamp", sort=False, observed=True):
                # Every target at this timestamp sees the same old user history.
                for row in block.itertuples(index=False):
                    history = histories.get(row.user_id)
                    if not history:
                        skipped[row.split] += 1
                        continue
                    example = {
                        "user_id": int(row.user_id),
                        "target_item_id": int(row.item_id),
                        "timestamp": int(row.timestamp),
                        "history_item_ids": list(history),
                    }
                    outputs[row.split].write(json.dumps(example) + "\n")
                    counts[row.split] += 1
                # Rows are sorted by user_id/item_id: tie updates are deterministic.
                for row in block.itertuples(index=False):
                    if row.warm:
                        history = histories.get(row.user_id)
                        if history is None:
                            history = histories[row.user_id] = deque(maxlen=history_length)
                        history.append(int(row.item_id))

        manifest = {
            "category": category_dir.name,
            "source_files": [
                {"path": str(path.resolve()), "bytes": path.stat().st_size}
                for path in (catalog_path, events_path)
            ],
            "parameters": {"history_length": history_length, "min_history": 1},
            "protocol": {
                "targets": "eligible=1 events",
                "context": "eligible items with catalog.train_count > 0; repeated items retained",
                "timestamps": "strictly earlier events; item_id ascending for tied history updates",
                "evaluation": "rolling warm context, including earlier validation/test events",
                "cold_context": False,
            },
            "counts": counts,
            "skipped_no_history": skipped,
        }
        (ready / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        ready.rename(destination)
    return manifest


def iter_examples(path):
    """Read one plain or compressed JSON Lines example file."""
    yield from iter_jsonl(path)
