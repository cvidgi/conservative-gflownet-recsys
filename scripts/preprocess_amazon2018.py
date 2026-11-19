#!/usr/bin/env python3
"""Preprocess local Amazon Reviews 2018 reviews and metadata."""

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ("Video_Games", "CDs_and_Vinyl", "Movies_and_TV")


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess Amazon Reviews 2018; all three categories by default.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--category", action="append", choices=CATEGORIES,
        help="Select a category; repeat to select several.",
    )
    selection.add_argument(
        "--all", action="store_true", help="Process all three categories.",
    )
    parser.add_argument(
        "--raw-dir", type=Path, default=PROJECT_ROOT / "data/raw/amazon2018",
        help="Directory containing local review and metadata files.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "data/processed/amazon2018",
        help="Parent directory for processed category directories.",
    )
    parser.add_argument("--min-user-interactions", type=int, default=5)
    parser.add_argument("--min-item-interactions", type=int, default=5)
    parser.add_argument("--max-title-words", type=int, default=20)
    args = parser.parse_args()

    # Prefer this project's package over a separately installed HF datasets.
    sys.path.insert(0, str(PROJECT_ROOT))
    from datasets.amazon2018 import preprocess_amazon2018

    categories = dict.fromkeys(args.category or CATEGORIES)
    for category in categories:
        print(f"{category}: preprocessing...", flush=True)
        summary = preprocess_amazon2018(
            category, args.raw_dir, args.output_dir,
            min_user_interactions=args.min_user_interactions,
            min_item_interactions=args.min_item_interactions,
            max_title_words=args.max_title_words,
        )
        print(
            f"{category}: {json.dumps(summary.get('counts', summary), ensure_ascii=False)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
