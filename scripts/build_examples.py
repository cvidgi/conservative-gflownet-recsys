#!/usr/bin/env python3
"""Build rolling history-to-next-item examples from prepared event tables."""

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ("Video_Games", "CDs_and_Vinyl", "Movies_and_TV")


def main():
    parser = argparse.ArgumentParser(
        description="Build history-to-next-item examples; all three categories by default.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--category", action="append", choices=CATEGORIES,
                           help="Select a category; repeat to select several.")
    selection.add_argument("--all", action="store_true", help="Process all three categories.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data/processed/amazon2018",
                        help="Parent directory containing prepared category directories.")
    parser.add_argument("--output-dir", type=Path,
                        help="Optional output parent; default: <data-dir>/<category>/examples.")
    parser.add_argument("--history-length", type=int, default=10,
                        help="Maximum number of earlier warm items in each history.")
    args = parser.parse_args()

    sys.path.insert(0, str(PROJECT_ROOT))
    from datasets.examples import build_examples

    for category in dict.fromkeys(args.category or CATEGORIES):
        destination = args.output_dir / category if args.output_dir is not None else None
        print(f"{category}: building examples...", flush=True)
        manifest = build_examples(args.data_dir / category, destination,
                                  history_length=args.history_length)
        print(f"{category}: {json.dumps(manifest['counts'])}", flush=True)


if __name__ == "__main__":
    main()
