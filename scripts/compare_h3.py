#!/usr/bin/env python3
"""Paired cold NDCG@10 difference and overall free invalid-rate constraint for H3."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRIC = "constrained_ndcg@10"


def compare(baseline, candidate, *, samples=1000, seed=0):
    import pandas as pd

    from metrics import user_bootstrap

    def load(directory):
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        frame = pd.read_csv(directory / "examples.csv", keep_default_na=False)
        if len(frame) != summary["examples"] or frame.empty or METRIC not in frame:
            raise ValueError(f"{directory} must contain a complete evaluation with NDCG@10")
        return summary, frame.set_index("example_index", verify_integrity=True).sort_index()

    first, a = load(baseline)
    second, b = load(candidate)
    if first.get("catalog_sha256") != second.get("catalog_sha256"):
        raise ValueError("Both runs must use the same catalog and training split")
    settings = ("split", "ks", "num_beams", "max_length", "reserve_item_tokens", "precision")
    if any(first["arguments"].get(key) != second["arguments"].get(key) for key in settings):
        raise ValueError("Both runs must use the same split and decoding settings")
    keys = ["user_id", "target_item_id", "target_group", "cold_source"]
    if not a[keys].equals(b[keys]) or first.get("prompts_sha256") != second.get("prompts_sha256"):
        raise ValueError("Both runs must evaluate the same examples, prompts and cold groups")

    split = first["arguments"]["split"]
    group = f"cold_{split}"
    mask = a["target_group"].eq(group)

    def gain(keep):
        if not keep.any():
            return None
        x, y = a.loc[keep, METRIC], b.loc[keep, METRIC]
        users = a.loc[keep, "user_id"]
        delta, low, high = user_bootstrap(y - x, users, samples=samples, seed=seed)
        return {"examples": len(x), "users": users.nunique(), "baseline": x.mean(),
                "candidate": y.mean(), "delta": delta, "low": low, "high": high}

    cold = gain(mask)
    before, after = first["invalid_rate"]["free"], second["invalid_rate"]["free"]
    # Avoid rejecting a difference of exactly one percentage point due to rounding.
    within_limit = after - before <= 0.01 + 1e-12
    return {
        "split": split, "target_group": group, "metric": METRIC,
        "cold": cold,
        "by_cold_source": {source: gain(mask & a["cold_source"].eq(source))
                           for source in ("natural", "holdout")},
        "free_invalid_rate": {"baseline": before, "candidate": after, "delta": after - before,
                              "within_limit": within_limit},
        "meets_h3": None if cold is None else cold["delta"] > 0 and within_limit,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="CFlower evaluation directory.")
    parser.add_argument("--candidate", type=Path, required=True, help="Two-level evaluation directory.")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    sys.path.insert(0, str(PROJECT_ROOT))
    result = compare(args.baseline, args.candidate, samples=args.samples, seed=args.seed)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
