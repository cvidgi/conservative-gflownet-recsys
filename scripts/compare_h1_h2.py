#!/usr/bin/env python3
"""Compare Flower and CFlower with paired user bootstrap across decoding modes."""

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.check_penalties import check_model

MODES = ("free", "constrained", "catalog")
SETTINGS = ("split", "num_beams", "max_length", "reserve_item_tokens", "precision")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--subtb", "--flower", type=Path, nargs="+", required=True)
    parser.add_argument("--csubtb", "--cflower", type=Path, nargs="+", required=True)
    parser.add_argument("--training-seeds", type=int, nargs="+", help="Paired seed order for both directory lists.")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path, help="Also write a Markdown report of the paired contrasts.")
    args = parser.parse_args()
    if args.output and args.report and args.output.resolve() == args.report.resolve():
        parser.error("--report and --output must be different files")
    try:
        report = compare(args.subtb, args.csubtb, args.training_seeds, samples=args.samples, seed=args.seed)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    text = json.dumps(report, ensure_ascii=False, indent=2, default=float, allow_nan=False)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
    if args.report is not None:
        from analysis.decoding_gaps import markdown
        args.report.write_text(markdown(report), encoding="utf-8")
    print(text, flush=True)


def compare(subtb, csubtb, training_seeds, *, samples=1000, seed=0):
    import pandas as pd

    from analysis.decoding_gaps import contrasts, evaluation_columns
    from metrics import user_bootstrap

    if not subtb or len(subtb) != len(csubtb) or samples < 1 or seed < 0:
        raise ValueError("Provide pairs of runs, positive --samples and a nonnegative --seed")
    seeds = training_seeds or []
    if (len(subtb) > 1 or training_seeds is not None) and not len(set(seeds)) == len(seeds) == len(subtb):
        raise ValueError("Specify distinct --training-seeds in the same order as both lists of runs")

    frames, cells, invalid, losses = {}, {}, {}, {}
    reference = fingerprint = None
    for variant, directories in (("subtb", subtb), ("csubtb", csubtb)):
        rows, rates = [], []
        losses[variant] = []
        for directory in directories:
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            loss = check_model(directory, summary, "Flower" if variant == "subtb" else "CFlower")
            losses[variant].append(loss)
            args = summary.get("arguments", {})
            key = (summary.get("catalog_sha256"), summary.get("prompts_sha256"), *(args.get(k) for k in SETTINGS))
            frame = pd.read_csv(directory / "examples.csv").set_index("example_index", verify_integrity=True).sort_index()
            ids = frame[["user_id", "target_item_id"]]
            if (frame.empty or frame.index.hasnans or ids.isna().any().any()
                    or len(frame) != summary.get("examples", len(frame))):
                raise ValueError(f"Incomplete examples.csv in {directory}")
            metrics = evaluation_columns(frame)
            names = {col.removeprefix("free_") for col in metrics if col.startswith(("free_hr@", "free_ndcg@"))}
            constrained = {col.removeprefix("constrained_") for col in metrics
                           if col.startswith(("constrained_hr@", "constrained_ndcg@"))}
            if not names or names != constrained:
                raise ValueError("Both search modes must have the same HR and NDCG cutoffs")
            if reference is None:
                reference, fingerprint, expected = ids, key, names
                catalog_mask = pd.Series(True, index=ids.index)
            elif key != fingerprint or not ids.equals(reference) or names != expected:
                raise ValueError("Runs must use identical catalogs, prompts, examples and decoding settings")
            # Rank metrics exist for all prompts of sampled users, or for none of them.
            columns = [f"catalog_{name}" for name in sorted(names)]
            available = metrics.reindex(columns=columns).notna()
            keep = available.all(axis=1)
            if not keep.equals(available.any(axis=1)) or keep.groupby(ids.user_id).nunique().gt(1).any():
                raise ValueError(f"Incomplete catalog ranking for a selected user in {directory}")
            catalog_mask &= keep
            rows.append(metrics)
            rates.append(summary["invalid_rate"])
        frames[variant] = rows
        invalid[variant] = pd.DataFrame(rates).mean().to_dict()
    for a, b in zip(losses["subtb"], losses["csubtb"]):
        if a and b and any(a.get(k) != b.get(k) for k in ("beta", "length_weight")):
            raise ValueError("Flower and CFlower must use the same beta and length_weight")

    for variant, rows in frames.items():
        for row in rows:
            row.loc[~catalog_mask, row.columns.str.startswith("catalog_")] = float("nan")
        means = pd.DataFrame([row.mean() for row in rows])
        cells[variant] = {
            name: {"mean": float(values.mean()), "std": float(values.std()) if values.count() > 1 else None}
            for name, values in means.items() if values.notna().any()
        }
    users = reference["user_id"]
    gaps = [c - s for s, c in zip(frames["subtb"], frames["csubtb"])]
    averaged = sum(gaps) / len(gaps)

    def interval(values, keep):
        paired, ids = values[keep], users[keep]
        if ids.nunique() < 2:
            return {"mean": float(paired.mean()), "low": None, "high": None}
        mean, low, high = user_bootstrap(paired, ids, samples=samples, seed=seed)
        return {"mean": mean, "low": low, "high": high}

    def population(keep):
        rates = {}
        for mode in ("free", "constrained"):
            col = f"{mode}_invalid_rate"
            if col in averaged and keep.any() and averaged[col][keep].notna().all():
                rates[mode] = {
                    "flower": float(sum(row[col][keep].mean() for row in frames["subtb"]) / len(gaps)),
                    "cflower": float(sum(row[col][keep].mean() for row in frames["csubtb"]) / len(gaps)),
                    "delta": interval(averaged[col], keep),
                }
        return {"examples": int(keep.sum()), "users": int(users[keep].nunique()), "invalid_rate_change": rates}

    everyone = users.notna()
    report = {
        **population(everyone), "pairs": len(gaps), "training_seeds": training_seeds,
        "penalties_verified": all(losses["subtb"] + losses["csubtb"]), "losses": losses,
        "invalid_rate": invalid, "invalid_k": max(int(n.split("@")[1]) for n in expected),
        "scores": cells, "catalog_subset": population(catalog_mask),
        "bootstrap_samples": samples, "bootstrap_seed": seed, "metrics": {},
    }
    for name in sorted(col.removeprefix("free_") for col in averaged if col.startswith("free_") and "@" in col):
        delta = {mode: averaged[f"{mode}_{name}"] for mode in MODES if f"{mode}_{name}" in averaged}
        if name.startswith(("arp@", "arp_valid@")):
            result = {
                f"delta_{mode}": {**interval(values, values.notna()), "examples": int(values.count())}
                for mode, values in delta.items() if values.notna().any()
            }
            if result:
                report["metrics"][name] = result
            continue
        if name not in expected:
            continue
        if f"compact_{name}" in averaged:
            delta["compact"] = averaged[f"compact_{name}"]
        result = contrasts(delta, everyone, interval)
        if catalog_mask.any():
            matched = result.copy() if catalog_mask.all() else contrasts(delta, catalog_mask, interval)
            result["matched_catalog"] = matched
            result["delta_catalog"] = matched["delta_catalog"]
        free = result["delta_free"]
        result["relative_gap_reduction"] = (
            result["D"]["mean"] / free["mean"] if free["low"] is not None and free["low"] > 0 else None
        )
        per_seed = [float(gap[f"constrained_{name}"].mean()) for gap in gaps]
        result["delta_constrained_by_seed"] = per_seed
        if name.startswith("ndcg@"):
            low = result["D"]["low"]
            result["h1_supported"] = low > 0 if low is not None else None
        low = result["delta_constrained"]["low"]
        result["h2_supported"] = low > 0 and min(per_seed) > 0 if len(per_seed) >= 3 and low is not None else None
        report["metrics"][name] = result
    return report


if __name__ == "__main__":
    main()
