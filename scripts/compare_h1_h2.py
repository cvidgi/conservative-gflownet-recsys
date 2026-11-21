#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODES = ("free", "constrained", "catalog")


def main():
    parser = argparse.ArgumentParser(
        description="Paired user bootstrap of CSubTB - SubTB gaps from two evaluate_h1_h2.py runs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--subtb", type=Path, required=True)
    parser.add_argument("--csubtb", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    sys.path.insert(0, str(PROJECT_ROOT))
    import pandas as pd

    from metrics import user_bootstrap

    subtb = pd.read_csv(args.subtb / "examples.csv")
    csubtb = pd.read_csv(args.csubtb / "examples.csv")
    merged = subtb.merge(csubtb, on="example_index", suffixes=("_subtb", "_csubtb"), validate="one_to_one")
    if (len(merged) != len(subtb) or len(merged) != len(csubtb)
            or not merged["user_id_subtb"].eq(merged["user_id_csubtb"]).all()
            or not merged["target_item_id_subtb"].eq(merged["target_item_id_csubtb"]).all()):
        raise ValueError("Both runs must evaluate the same examples: use equal --split, --max-examples and --seed")
    users = merged["user_id_subtb"]

    def interval(values, keep):
        mean, low, high = user_bootstrap(values[keep], users[keep], samples=args.samples, seed=args.seed)
        return {"mean": mean, "low": low, "high": high}

    everyone = users.notna()
    report = {
        "examples": len(merged), "users": int(users.nunique()),
        "invalid_rate": {
            name: json.loads((directory / "summary.json").read_text(encoding="utf-8"))["invalid_rate"]
            for name, directory in (("subtb", args.subtb), ("csubtb", args.csubtb))
        },
        "metrics": {},
    }
    names = sorted({column[len("free_"):] for column in subtb if column.startswith("free_") and "@" in column})
    for name in names:
        delta = {mode: merged[f"{mode}_{name}_csubtb"] - merged[f"{mode}_{name}_subtb"]
                 for mode in MODES if f"{mode}_{name}_subtb" in merged}
        result = {
            "delta_free": interval(delta["free"], everyone),
            "delta_constrained": interval(delta["constrained"], everyone),
            "D": interval(delta["free"] - delta["constrained"], everyone),
        }
        free = result["delta_free"]
        result["explained_by_validity"] = (
            1 - result["delta_constrained"]["mean"] / free["mean"] if free["low"] > 0 else None
        )
        if "catalog" in delta and delta["catalog"].notna().any():
            result["delta_catalog"] = interval(delta["catalog"], delta["catalog"].notna())
        report["metrics"][name] = result

    text = json.dumps(report, ensure_ascii=False, indent=2, default=float)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
