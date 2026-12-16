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
    parser.add_argument("--subtb", type=Path, nargs="+", required=True)
    parser.add_argument("--csubtb", type=Path, nargs="+", required=True)
    parser.add_argument("--training-seeds", type=int, nargs="+", help="Paired seed order for both directory lists.")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if len(args.subtb) != len(args.csubtb) or (args.training_seeds is not None and
            len(set(args.training_seeds)) != len(args.training_seeds)):
        parser.error("Provide one pair of runs per distinct training seed")
    if len(args.subtb) > 1 or args.training_seeds is not None:
        if len(args.training_seeds or []) != len(args.subtb):
            parser.error("Specify --training-seeds in the same order as both lists of runs")

    sys.path.insert(0, str(PROJECT_ROOT))
    report = compare(args.subtb, args.csubtb, args.training_seeds, samples=args.samples, seed=args.seed)
    text = json.dumps(report, ensure_ascii=False, indent=2, default=float, allow_nan=False)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


def compare(subtb, csubtb, training_seeds, *, samples=1000, seed=0):
    import pandas as pd

    from metrics import user_bootstrap

    frames, cells, invalid = {}, {}, {}
    reference = fingerprint = None
    for variant, directories in (("subtb", subtb), ("csubtb", csubtb)):
        rows, rates = [], []
        for directory in directories:
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            key = (summary.get("catalog_sha256"), summary.get("prompts_sha256"))
            frame = pd.read_csv(directory / "examples.csv").set_index("example_index", verify_integrity=True).sort_index()
            ids = frame[["user_id", "target_item_id"]]
            metrics = frame.filter(like="@")
            # Legacy runs lack ARP, and a valid-only mean can be missing for either model.
            rank_missing = metrics.loc[:, ~metrics.columns.str.contains(r"_arp(?:_valid)?@")].isna()
            if reference is None:
                reference, fingerprint, missing = ids, key, rank_missing
            elif key != fingerprint or not ids.equals(reference) or not rank_missing.equals(missing):
                raise ValueError("Runs must use identical catalogs, prompts, examples and catalog-ranked users")
            rows.append(metrics)
            rates.append(summary["invalid_rate"])
        frames[variant] = rows
        means = pd.DataFrame([row.mean() for row in rows])
        cells[variant] = {
            name: {"mean": float(values.mean()), "std": float(values.std()) if values.count() > 1 else None}
            for name, values in means.items() if values.notna().any()
        }
        invalid[variant] = pd.DataFrame(rates).mean().to_dict()
    users = reference["user_id"]
    gaps = [c - s for s, c in zip(frames["subtb"], frames["csubtb"])]
    averaged = sum(gaps) / len(gaps)

    def interval(values, keep):
        mean, low, high = user_bootstrap(values[keep], users[keep], samples=samples, seed=seed)
        return {"mean": mean, "low": low, "high": high}

    everyone = users.notna()
    report = {
        "examples": len(users), "users": int(users.nunique()), "training_seeds": training_seeds,
        "invalid_rate": invalid, "scores": cells,
        "metrics": {},
    }
    names = sorted(column[len("free_"):] for column in averaged if column.startswith("free_"))
    for name in names:
        delta = {mode: averaged[f"{mode}_{name}"] for mode in MODES if f"{mode}_{name}" in averaged}
        if name.startswith(("arp@", "arp_valid@")):
            # Popularity is descriptive. Use examples paired across all seeds for each mode.
            result = {
                f"delta_{mode}": {**interval(values, values.notna()), "examples": int(values.count())}
                for mode, values in delta.items() if values.notna().any()
            }
            if result:
                report["metrics"][name] = result
            continue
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
        per_seed = [float(gap[f"constrained_{name}"].mean()) for gap in gaps]
        result["delta_constrained_by_seed"] = per_seed
        if name.startswith("ndcg@"):
            result["h1_supported"] = result["D"]["low"] > 0
        result["h2_supported"] = (result["delta_constrained"]["low"] > 0 and min(per_seed) > 0
                                  if len(per_seed) >= 3 else None)
        report["metrics"][name] = result
    return report


if __name__ == "__main__":
    main()
