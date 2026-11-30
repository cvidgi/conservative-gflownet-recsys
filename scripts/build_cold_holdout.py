#!/usr/bin/env python3
"""Build a prepared dataset with artificial validation and test cold items."""

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(
        description="Add item holdout to a prepared Amazon 2018 category.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data/processed/amazon2018/Video_Games",
                        help="Prepared category directory before item holdout.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New prepared category directory.")
    parser.add_argument("--validation-cold-fraction", type=float, default=0.0,
                        help="Minimum share of distinct validation targets that are cold.")
    parser.add_argument("--test-cold-fraction", type=float, default=0.0,
                        help="Minimum share of distinct test targets unseen in train and validation.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for choosing holdout items.")
    parser.add_argument("--history-length", type=int, default=10)
    args = parser.parse_args()

    sys.path.insert(0, str(PROJECT_ROOT))
    from datasets.item_holdout import build_cold_holdout

    try:
        manifest = build_cold_holdout(
            args.data_dir, args.output_dir, validation_fraction=args.validation_cold_fraction,
            test_fraction=args.test_cold_fraction, seed=args.seed, history_length=args.history_length,
        )
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        parser.error(str(error))
    holdout = manifest["holdout"]
    summary = {
        "output_dir": str(args.output_dir), "seed": args.seed,
        "target_fraction": holdout["target_fraction"], "baseline": holdout["baseline"],
        "achieved": holdout["achieved"],
        "holdout_items": {split: len(items) for split, items in holdout["item_ids"].items()},
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
