#!/usr/bin/env python3
"""Run exactly the requested H3 penalties, one fresh training process per alpha."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys


SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
PRECISIONS = {
    "bf16": "full-bf16", "bfloat16": "full-bf16", "full-bf16": "full-bf16",
    "float32": "float32", "fp32": "float32", "float": "float32", "amp-bf16": "bfloat16",
    "float16": "float16", "fp16": "float16", "auto": "auto",
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--alphas", "--alpha-new", type=float, nargs="+", required=True, metavar="A",
                   help="Values of alpha_new. Include alpha_invalid for the CFlower baseline.")
    p.add_argument("--alpha-invalid", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/amazon2018/Video_Games")
    p.add_argument("--output-dir", type=Path, help="Experiment root. Defaults to outputs/h3/<dataset>/<category>.")
    p.add_argument("--model-name", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--precision", choices=PRECISIONS, default="bf16",
                   help="bf16 trains BF16 weights. float32 trains in FP32. amp-bf16 and float16 use FP32 weights.")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation-steps", type=int, default=16)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--offload-adam-gib", type=float, default=0.0,
                   help="GiB of AdamW moments to move to CPU between CUDA updates. Try 2 on a 16 GiB GPU.")
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--seed", type=int, default=42, help="Same training seed for each selected alpha.")
    p.add_argument("--eval-seed", type=int, default=0, help="Fixed subsample and paired bootstrap seed.")
    p.add_argument("--max-steps", type=int, help="Maximum optimizer updates per alpha.")
    p.add_argument("--max-train-examples", type=int)
    p.add_argument("--max-validation-examples", type=int, help="Limit validation for both selection and evaluation.")
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--max-item-tokens", type=int, default=136)
    p.add_argument("--num-beams", type=int, default=10)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--selection-metric", choices=("ndcg@10", "ce"), default="ndcg@10")
    p.add_argument("--split", choices=("validation", "test"), default="validation",
                   help="Evaluation only. Checkpoint selection always uses validation.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--train-only", action="store_true", help="Skip final evaluation and comparison.")
    mode.add_argument("--eval-only", action="store_true", help="Use existing best checkpoints.")
    p.add_argument("--dry-run", action="store_true", help="Print all commands without loading data or models.")
    args = p.parse_args(argv)
    if not 0 <= args.offload_adam_gib < math.inf:
        p.error("--offload-adam-gib must be finite and nonnegative")
    if not math.isfinite(args.alpha_invalid) or args.alpha_invalid <= 0:
        p.error("--alpha-invalid must be finite and positive")
    if any(not 0 <= a <= args.alpha_invalid for a in args.alphas):
        p.error("each alpha must satisfy 0 <= alpha_new <= alpha_invalid")
    if len(set(args.alphas)) != len(args.alphas):
        p.error("duplicate alpha values would share a checkpoint")
    if any(not 0 < x < math.inf for x in (args.beta, args.learning_rate)):
        p.error("--beta and --learning-rate must be finite and positive")
    if args.num_beams < 10 or min(args.seed, args.eval_seed) < 0:
        p.error("use at least 10 beams and nonnegative seeds")
    if any(n is not None and n < 1 for n in (args.epochs, args.batch_size, args.gradient_accumulation_steps,
                                            args.log_every, args.max_length, args.max_item_tokens, args.max_steps,
                                            args.max_train_examples, args.max_validation_examples)):
        p.error("lengths, batch, step and example counts must be positive")
    args.data_dir = args.data_dir.resolve()
    if args.output_dir is None:
        args.output_dir = ROOT / "outputs/h3" / args.data_dir.parent.name / args.data_dir.name
    return args


def run_dir(args, alpha):
    def label(value):
        return str(int(value)) if value.is_integer() else str(value)
    return (args.output_dir / f"seed_{args.seed}" / f"invalid_{label(args.alpha_invalid)}"
            / f"new_{label(alpha)}")


def commands(args):
    """Keep training RNG, evaluation subset, and initial weights fixed across variants."""
    precision = PRECISIONS[args.precision]
    common = ["--data-dir", args.data_dir, "--device", args.device, "--batch-size", args.batch_size,
              "--max-length", args.max_length, "--max-item-tokens", args.max_item_tokens,
              "--num-beams", args.num_beams]
    for alpha in args.alphas:
        out = run_dir(args, alpha)
        if not args.eval_only:
            variant = "cflower" if alpha == args.alpha_invalid else "two-level"
            cmd = [sys.executable, SCRIPTS / "train_recommender.py", *common,
                   "--output-dir", out, "--model-name", args.model_name, "--variant", variant,
                   "--alpha-invalid", args.alpha_invalid, "--beta", args.beta,
                   "--precision", precision, "--gradient-accumulation-steps", args.gradient_accumulation_steps,
                   "--learning-rate", args.learning_rate, "--epochs", args.epochs, "--seed", args.seed,
                   "--validation-seed", args.eval_seed, "--selection-metric", args.selection_metric,
                   "--log-every", args.log_every, "--save-best-only"]
            if variant == "two-level":
                cmd.extend(["--alpha-new", alpha])
            if args.gradient_checkpointing:
                cmd.append("--gradient-checkpointing")
            if args.offload_adam_gib:
                cmd.extend(["--offload-adam-gib", args.offload_adam_gib])
            if args.local_files_only:
                cmd.append("--local-files-only")
            for flag, limit in (("--max-steps", args.max_steps), ("--max-train-examples", args.max_train_examples),
                                ("--max-validation-examples", args.max_validation_examples)):
                if limit is not None:
                    cmd.extend([flag, limit])
            yield cmd
        if not args.train_only:
            cmd = [sys.executable, SCRIPTS / "evaluate_h1_h2.py", *common,
                   "--checkpoint", out / "best", "--local-files-only", "--output-dir", out / args.split,
                   "--split", args.split, "--seed", args.eval_seed, "--catalog-users", 0,
                   "--reserve-item-tokens", "--precision", "bfloat16" if precision == "full-bf16" else "float32"]
            if args.split == "validation" and args.max_validation_examples is not None:
                cmd.extend(["--max-examples", args.max_validation_examples])
            yield cmd
    if not args.train_only and args.alpha_invalid in args.alphas:
        baseline = run_dir(args, args.alpha_invalid) / args.split
        for alpha in args.alphas:
            if alpha != args.alpha_invalid:
                candidate = run_dir(args, alpha) / args.split
                yield [sys.executable, SCRIPTS / "compare_h3.py", "--baseline", baseline,
                       "--candidate", candidate, "--seed", args.eval_seed, "--output", candidate / "comparison.json"]


def main():
    args = parse_args()
    if not args.dry_run:
        # Fail before an expensive first run if a later one would overwrite data.
        catalog = args.data_dir / "catalog.csv.gz"
        required = {catalog}
        if not args.train_only:
            required.add(args.data_dir / "examples" / f"{args.split}.jsonl.gz")
        if not args.eval_only:
            required.update(args.data_dir / "examples" / f"{s}.jsonl.gz" for s in ("train", "validation"))
        for path in sorted(required):
            if not path.is_file():
                sys.exit(f"Missing data file: {path}. Check --data-dir.")
        fingerprint = hashlib.sha256(catalog.read_bytes()).hexdigest() if args.eval_only else None
        for alpha in args.alphas:
            out = run_dir(args, alpha)
            if args.eval_only:
                if not (out / "best/config.json").is_file() or not (out / "data_config.json").is_file():
                    sys.exit(f"Missing checkpoint or training metadata: {out}")
                data = json.loads((out / "data_config.json").read_text(encoding="utf-8"))
                if data["catalog_sha256"] != fingerprint:
                    sys.exit(f"Catalog differs from the training split for {out}. Check --data-dir.")
            destination = out / args.split if args.eval_only else out
            if destination.exists():
                sys.exit(f"{destination} already exists. Choose a new --output-dir or different alphas.")
    for cmd in commands(args):
        argv = list(map(str, cmd))
        print(subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv), flush=True)
        if not args.dry_run:
            result = subprocess.run(argv)
            if result.returncode:
                sys.exit(result.returncode)


if __name__ == "__main__":
    main()
