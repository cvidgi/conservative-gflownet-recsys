#!/usr/bin/env python3
"""Identify saved models by the loss actually used, without Torch or the GPU."""

import argparse
import json
import math
from pathlib import Path
import sys


def variant(loss):
    beta, invalid, new = (loss[key] for key in ("beta", "alpha_invalid", "alpha_new"))
    if not all(math.isfinite(x) and x >= 0 for x in (beta, invalid, new)):
        raise ValueError(f"Bad loss configuration: {loss}")
    if beta == 0:
        return "SFT"
    if invalid == new:
        return "Flower" if invalid == 0 else "CFlower"
    return "two-level"


def check_model(directory, summary, expected):
    """Use embedded metadata, falling back to training_config for older test runs."""
    loss = summary.get("loss")
    if loss is None:
        checkpoint = summary.get("arguments", {}).get("checkpoint")
        candidates = [Path(checkpoint)] if checkpoint else []
        if checkpoint and Path(checkpoint).name == "best":
            candidates.append(directory.parent / "best")
        for path in candidates:
            metadata = path / "training_config.json"
            if metadata.is_file():
                loss = json.loads(metadata.read_text(encoding="utf-8"))["loss"]
                break
    if loss is None:
        print(f"Warning: cannot verify {expected} penalties for {directory}. "
              "Check best/training_config.json at the training site.", file=sys.stderr)
        return None
    actual = variant(loss)
    if actual != expected:
        raise ValueError(f"{directory}: expected {expected}, found {actual} "
                         f"(alpha_invalid={loss['alpha_invalid']}, alpha_new={loss['alpha_new']}, "
                         f"beta={loss['beta']}). Flower requires both penalties to be zero and beta > 0.")
    return loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    paths = sorted(args.root.rglob("training_config.json"))
    if not paths:
        parser.error(f"No training_config.json found in {args.root}")
    for path in paths:
        config = json.loads(path.read_text(encoding="utf-8"))
        loss = config.get("loss")
        if loss is None:
            print(f"Unknown loss: {path}")
            continue
        print(f"{variant(loss):10} alpha_invalid={loss['alpha_invalid']:g}  alpha_new={loss['alpha_new']:g}  "
              f"beta={loss['beta']:g}  seed={config.get('training', {}).get('seed', '?')}  {path.parent}")


if __name__ == "__main__":
    main()
