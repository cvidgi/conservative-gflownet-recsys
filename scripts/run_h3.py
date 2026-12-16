#!/usr/bin/env python3
"""Run the requested H3 penalties or the unpenalized Flower baseline with the same training recipe."""

import argparse
from copy import copy
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

if __package__:
    from .training_options import add_speed_options, check_speed_options
else:
    from training_options import add_speed_options, check_speed_options


SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
PRECISIONS = {
    "bf16": "full-bf16", "bfloat16": "full-bf16", "full-bf16": "full-bf16",
    "float32": "float32", "fp32": "float32", "float": "float32", "amp-bf16": "bfloat16",
    "float16": "float16", "fp16": "float16", "auto": "auto",
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    variants = p.add_mutually_exclusive_group(required=True)
    variants.add_argument("--alphas", "--alpha-new", type=float, nargs="+", default=[], metavar="A",
                          help="Values of alpha_new. Zero retains the invalid penalty. "
                               "Include alpha_invalid for the CFlower baseline.")
    variants.add_argument("--flower", action="store_true",
                          help="Run Flower with both penalties zero under seed_<seed>/flower.")
    p.add_argument("--alpha-invalid", type=float, default=1.0, help="Invalid penalty for --alphas only.")
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/amazon2018/Video_Games")
    p.add_argument("--output-dir", type=Path, help="Experiment root. Defaults to outputs/h3/<dataset>/<category>.")
    p.add_argument("--model-name", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--precision", choices=PRECISIONS, default="bf16",
                   help="bf16 trains BF16 weights. float32 trains in FP32. amp-bf16 and float16 use FP32 weights.")
    p.add_argument("--fast", action="store_true",
                   help="LoRA, grouped prompts, fast sampler, batch 4 x 4, no checkpointing. Add --compile separately.")
    add_speed_options(p)
    sweeps = p.add_mutually_exclusive_group()
    sweeps.add_argument("--sweep-batches", type=int, nargs="+", metavar="N",
                        help="Benchmark microbatch sizes at a fixed effective batch. With --compile test both modes.")
    sweeps.add_argument("--sweep-accumulations", type=int, nargs="+", metavar="N",
                        help="Compare examples/s at different effective batches with fixed microbatch.")
    sweeps.add_argument("--sweep-samplers", action="store_true",
                        help="Compare original fast mode, bucketing, device trie and (on CUDA) graph replay.")
    p.set_defaults(fast_sampler=None, share_prompt=None, bucket_window=None)
    p.add_argument("--batch-size", type=int, help="Default 1, or 4 with --fast.")
    p.add_argument("--gradient-accumulation-steps", type=int, help="Default 16, or 4 with --fast.")
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--num-workers", type=int, default=0)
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
    p.add_argument("--selection-metric", choices=("ndcg@10", "ce"),
                   help="Defaults to NDCG@10, or CE for one epoch followed by final validation.")
    p.add_argument("--split", choices=("validation", "test"), default="validation",
                   help="Evaluation only. Checkpoint selection always uses validation.")
    p.add_argument("--catalog-users", type=int, default=0,
                   help="Users for exact catalog ranking in final evaluation (-1 for all, 0 to skip).")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--train-only", action="store_true", help="Skip final evaluation and comparison.")
    mode.add_argument("--eval-only", action="store_true", help="Use existing best checkpoints.")
    p.add_argument("--dry-run", action="store_true", help="Print all commands without loading data or models.")
    args = p.parse_args(argv)
    args.lora = args.lora or args.fast
    for key, default in (("fast_sampler", args.fast), ("share_prompt", args.fast),
                         ("batch_size", 4 if args.fast else 1),
                         ("gradient_accumulation_steps", 4 if args.fast else 16),
                         ("gradient_checkpointing", not args.fast)):
        if getattr(args, key) is None:
            setattr(args, key, default)
    if args.benchmark_steps:
        args.train_only = True
    if args.selection_metric is None:
        single = args.epochs == 1 and not args.train_only and args.split == "validation"
        args.selection_metric = "ce" if single else "ndcg@10"
    if args.bucket_window is None:
        args.bucket_window = max(256, args.batch_size * args.gradient_accumulation_steps) if (
            args.fast and args.fast_sampler) else 0
    check_speed_options(p, args)
    if not 0 <= args.offload_adam_gib < math.inf:
        p.error("--offload-adam-gib must be finite and nonnegative")
    if args.flower:
        args.alpha_invalid = 0.0
    elif not math.isfinite(args.alpha_invalid) or args.alpha_invalid <= 0:
        p.error("--alpha-invalid must be finite and positive")
    if any(not 0 <= a <= args.alpha_invalid for a in args.alphas):
        p.error("each alpha must satisfy 0 <= alpha_new <= alpha_invalid")
    if len(set(args.alphas)) != len(args.alphas):
        p.error("duplicate alpha values would share a checkpoint")
    if any(not 0 < x < math.inf for x in (args.beta, args.learning_rate)):
        p.error("--beta and --learning-rate must be finite and positive")
    if args.num_beams < 10 or min(args.seed, args.eval_seed) < 0:
        p.error("use at least 10 beams and nonnegative seeds")
    if args.catalog_users < -1:
        p.error("--catalog-users must be -1 or nonnegative")
    if any(n is not None and n < 1 for n in (args.epochs, args.batch_size, args.gradient_accumulation_steps,
                                            args.log_every, args.max_length, args.max_item_tokens, args.max_steps,
                                            args.max_train_examples, args.max_validation_examples)):
        p.error("lengths, batch, step and example counts must be positive")
    if args.sweep_batches or args.sweep_accumulations or args.sweep_samplers:
        if not args.benchmark_steps or len(requested_runs(args)) != 1:
            p.error("Benchmark sweeps require --benchmark-steps and one variant")
    if args.sweep_samplers and (not args.bucket_window or args.device_trie):
        p.error("--sweep-samplers needs bucketing enabled and chooses --device-trie and --cuda-graphs itself")
    if args.sweep_accumulations:
        counts = args.sweep_accumulations
        if min(counts) < 1 or len(set(counts)) != len(counts):
            p.error("Accumulation counts must be distinct and positive")
        if args.bucket_window and args.batch_size * max(counts) > args.bucket_window:
            p.error("Increase --bucket-window to fit the largest effective batch")
    if args.sweep_batches:
        effective = args.batch_size * args.gradient_accumulation_steps
        if (len(set(args.sweep_batches)) != len(args.sweep_batches)
                or any(n < 1 or effective % n for n in args.sweep_batches)):
            p.error(f"Batch sizes must be distinct positive divisors of {effective}")
    args.data_dir = args.data_dir.resolve()
    if args.output_dir is None and args.benchmark_steps:
        args.output_dir = ROOT / "outputs/benchmarks" / args.data_dir.name / datetime.now().strftime("%Y%m%d-%H%M%S")
    if args.output_dir is None:
        args.output_dir = ROOT / "outputs/h3" / args.data_dir.parent.name / args.data_dir.name
    return args


def requested_runs(args):
    """Flower has no H3 alpha, unlike the two-level variant with alpha_new=0."""
    return (None,) if args.flower else args.alphas


def run_dir(args, alpha=None):
    base = args.output_dir / f"seed_{args.seed}"
    if args.flower:
        return base / "flower"

    def label(value):
        return str(int(value)) if value.is_integer() else str(value)
    return base / f"invalid_{label(args.alpha_invalid)}" / f"new_{label(alpha)}"


def commands(args):
    """Keep training RNG, evaluation subset, and initial weights fixed across variants."""
    precision = PRECISIONS[args.precision]
    common = ["--data-dir", args.data_dir, "--device", args.device, "--batch-size", args.batch_size,
              "--max-length", args.max_length, "--max-item-tokens", args.max_item_tokens,
              "--num-beams", args.num_beams]
    for alpha in requested_runs(args):
        out = run_dir(args, alpha)
        if not args.eval_only:
            variant = "flower" if args.flower else ("cflower" if alpha == args.alpha_invalid else "two-level")
            cmd = [sys.executable, SCRIPTS / "train_recommender.py", *common,
                   "--output-dir", out, "--model-name", args.model_name, "--variant", variant,
                   "--beta", args.beta,
                   "--precision", precision, "--gradient-accumulation-steps", args.gradient_accumulation_steps,
                   "--learning-rate", args.learning_rate, "--epochs", args.epochs, "--seed", args.seed,
                   "--validation-seed", args.eval_seed, "--selection-metric", args.selection_metric,
                   "--log-every", args.log_every, "--num-workers", args.num_workers, "--save-best-only"]
            cmd.append("--tensorboard" if args.tensorboard else "--no-tensorboard")
            if args.lora:
                cmd.extend(["--lora", "--lora-rank", args.lora_rank, "--lora-alpha", args.lora_alpha,
                            "--lora-dropout", args.lora_dropout, "--lora-targets", *args.lora_targets])
                if args.lora_last_layers is not None:
                    cmd.extend(["--lora-last-layers", args.lora_last_layers])
            if args.compile:
                cmd.extend(["--compile", "--compile-backend", args.compile_backend])
            if args.fast_sampler:
                cmd.append("--fast-sampler")
            if args.bucket_window:
                cmd.extend(["--bucket-window", args.bucket_window])
            if args.device_trie:
                cmd.append("--device-trie")
            if args.cuda_graphs:
                cmd.append("--cuda-graphs")
            if args.share_prompt:
                cmd.append("--share-prompt")
            if args.benchmark_steps:
                cmd.extend(["--benchmark-steps", args.benchmark_steps, "--benchmark-warmup", args.benchmark_warmup])
            if not args.flower:
                cmd.extend(["--alpha-invalid", args.alpha_invalid])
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
                   "--split", args.split, "--seed", args.eval_seed, "--catalog-users", args.catalog_users,
                   "--reserve-item-tokens", "--precision", "bfloat16" if precision == "full-bf16" else "float32"]
            if args.tensorboard:
                cmd.extend(["--tensorboard-dir", out / "tensorboard"])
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


def run(args):
    if not args.dry_run:
        # Fail before an expensive first run if a later one would overwrite data.
        catalog = args.data_dir / "catalog.csv.gz"
        required = {catalog}
        if not args.train_only:
            required.add(args.data_dir / "examples" / f"{args.split}.jsonl.gz")
        if not args.eval_only:
            required.add(args.data_dir / "examples/train.jsonl.gz")
            if not args.benchmark_steps:
                required.add(args.data_dir / "examples/validation.jsonl.gz")
        for path in sorted(required):
            if not path.is_file():
                sys.exit(f"Missing data file: {path}. Check --data-dir.")
        fingerprint = hashlib.sha256(catalog.read_bytes()).hexdigest() if args.eval_only else None
        for alpha in requested_runs(args):
            out = run_dir(args, alpha)
            if args.eval_only:
                best = out / "best"
                adapter = (best / "adapter_config.json").is_file() and (best / "adapter_model.safetensors").is_file()
                if not ((best / "config.json").is_file() or adapter) or not (out / "data_config.json").is_file():
                    sys.exit(f"Missing checkpoint or training metadata: {out}")
                data = json.loads((out / "data_config.json").read_text(encoding="utf-8"))
                if data["catalog_sha256"] != fingerprint:
                    sys.exit(f"Catalog differs from the training split for {out}. Check --data-dir.")
                if args.flower and data.get("variant") != "flower":
                    sys.exit(f"Expected a Flower checkpoint in {out}. Check data_config.json.")
            destination = out / args.split if args.eval_only else out
            if destination.exists():
                sys.exit(f"{destination} already exists. Choose a new --output-dir or different alphas.")
    for cmd in commands(args):
        argv = list(map(str, cmd))
        print(subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv), flush=True)
        if not args.dry_run:
            subprocess.run(argv, check=True)


def benchmark_trials(args):
    """Change one aspect of training at a time."""
    if args.sweep_samplers:
        modes = [("original", 0, False, False), ("bucket", args.bucket_window, False, False),
                 ("device_trie", args.bucket_window, True, False)]
        if args.device.startswith("cuda"):
            modes.append(("cuda_graphs", args.bucket_window, True, True))
        for label, window, trie, graphs in modes:
            trial = copy(args)
            trial.bucket_window, trial.device_trie, trial.cuda_graphs = window, trie, graphs
            yield label, trial
    elif args.sweep_accumulations:
        for count in args.sweep_accumulations:
            trial = copy(args)
            trial.gradient_accumulation_steps = count
            yield f"accumulation_{count}", trial
    else:
        effective = args.batch_size * args.gradient_accumulation_steps
        for batch in args.sweep_batches:
            for compile_model in ([False, True] if args.compile else [False]):
                trial = copy(args)
                trial.batch_size = batch
                trial.gradient_accumulation_steps = effective // batch
                trial.compile = compile_model
                yield f"batch_{batch}" + ("_compiled" if compile_model else ""), trial


def sweep(args):
    """Run each candidate in a fresh process, so even CUDA OOM is isolated."""
    results = []
    for label, trial in benchmark_trials(args):
        trial.output_dir = args.output_dir / label
        try:
            run(trial)
        except subprocess.CalledProcessError as exc:
            if exc.returncode in (-2, 130):
                raise
            print(f"{label} failed (exit {exc.returncode}), skipping", file=sys.stderr)
            continue
        if not args.dry_run:
            path = run_dir(trial, requested_runs(trial)[0]) / "profile.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            results.append(dict(trial=label, batch_size=trial.batch_size,
                                accumulation=trial.gradient_accumulation_steps, compile=trial.compile,
                                bucket_window=trial.bucket_window, device_trie=trial.device_trie,
                                cuda_graphs=trial.cuda_graphs, examples_per_second=report["examples_per_second"],
                                mean_step_seconds=report["mean_step_seconds"],
                                peak_allocated_gib=report.get("peak_allocated_gib"),
                                stage_percent=report["stage_percent"]))
    if args.dry_run:
        return
    if not results:
        sys.exit("No benchmark completed successfully")
    results.sort(key=lambda result: result["examples_per_second"], reverse=True)
    (args.output_dir / "benchmark.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for result in results:
        print(json.dumps(result))
    best = results[0]
    flags = [f"--batch-size {best['batch_size']}", f"--gradient-accumulation-steps {best['accumulation']}",
             f"--bucket-window {best['bucket_window']}"]
    if best["compile"]:
        flags.append("--compile")
    if best["cuda_graphs"]:
        flags.append("--cuda-graphs")
    elif best["device_trie"]:
        flags.append("--device-trie")
    print("Fastest successful trial: " + " ".join(flags))


def main():
    args = parse_args()
    try:
        if args.sweep_batches or args.sweep_accumulations or args.sweep_samplers:
            sweep(args)
        else:
            run(args)
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)


if __name__ == "__main__":
    main()
