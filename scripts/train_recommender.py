#!/usr/bin/env python3
"""Train a recommender on prepared history-to-next-item examples."""

import argparse
import hashlib
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import sys

if __package__:
    from .training_options import add_speed_options, check_speed_options
else:
    from training_options import add_speed_options, check_speed_options


os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(
        description="Train SFT, Flower, CFlower or the two-level penalty variant.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir", type=Path,
        default=PROJECT_ROOT / "data/processed/amazon2018/Video_Games",
        help="Prepared category directory containing catalog.csv.gz.",
    )
    parser.add_argument(
        "--examples-dir", type=Path,
        help="Example directory; defaults to <data-dir>/examples.",
    )
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--variant", choices=("sft", "flower", "cflower", "two-level"), default="sft")
    parser.add_argument(
        "--output-dir", type=Path,
        help="Defaults to outputs/<variant>_<category> for Flow variants, outputs/sft_Video_Games for SFT.",
    )
    parser.add_argument("--beta", type=float, default=1.0, help="Weight of the Flow loss.")
    parser.add_argument(
        "--alpha", "--alpha-invalid", dest="alpha_invalid", type=float, default=1.0,
        help="Common CFlower penalty or the two-level penalty for tokens outside the catalog.",
    )
    parser.add_argument(
        "--alpha-new", type=float,
        help="Two-level penalty for catalog tokens outside train (defaults to 0.1).",
    )
    parser.add_argument("--length-weight", type=float, default=1.0, help="Weight base for Flow subtrajectory lengths.")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-item-tokens", type=int, default=128)
    parser.add_argument("--max-train-examples", type=int)
    parser.add_argument("--max-validation-examples", type=int)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--max-steps", type=int, help="Maximum optimizer updates.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:N or mps.")
    parser.add_argument("--precision", choices=("auto", "float32", "bfloat16", "float16", "full-bf16"),
                        default="auto", help="bfloat16/float16 use AMP and FP32 weights. "
                        "full-bf16 stores weights, gradients and AdamW moments in BF16.")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--offload-adam-gib", type=float, default=0.0,
                        help="GiB of AdamW moments to keep in CPU RAM between CUDA updates (0 disables).")
    parser.add_argument("--selection-metric", choices=("ce", "ndcg@10"), default="ce")
    parser.add_argument("--num-beams", type=int, default=10, help="Beam width for constrained validation.")
    parser.add_argument("--validation-seed", type=int,
                        help="Sample --max-validation-examples uniformly instead of taking the first rows.")
    parser.add_argument("--save-best-only", action="store_true",
                        help="Save best weights and tokenizer only, without optimizer state.")
    add_speed_options(parser)
    args = parser.parse_args()
    check_speed_options(parser, args)
    if args.tensorboard and find_spec("tensorboard") is None:
        parser.error("Install TensorBoard with python -m pip install -r requirements.txt or use --no-tensorboard.")
    use_flow = args.variant != "sft"
    if not use_flow and (args.share_prompt or args.fast_sampler):
        parser.error("--share-prompt and --fast-sampler require Flow training")
    if not 0 <= args.offload_adam_gib < math.inf:
        parser.error("--offload-adam-gib must be finite and nonnegative")
    if args.selection_metric == "ndcg@10" and args.num_beams < 10:
        parser.error("--num-beams must be at least 10 for NDCG@10")
    if any(n is not None and n < 1 for n in (args.max_train_examples, args.max_validation_examples,
                                            args.max_steps, args.epochs, args.batch_size,
                                            args.gradient_accumulation_steps, args.log_every)):
        parser.error("Example, step, epoch and batch counts must be positive")
    if args.output_dir is not None and args.output_dir.exists():
        parser.error(f"{args.output_dir} already exists. Choose a new --output-dir.")
    if use_flow and any(not math.isfinite(value) or value <= 0 for value in (args.beta, args.length_weight)):
        parser.error("--beta and --length-weight must be finite and positive for Flow training")
    if args.variant in ("cflower", "two-level") and not (0 <= args.alpha_invalid < math.inf):
        parser.error("--alpha must be finite and nonnegative")
    if args.alpha_new is not None and args.variant != "two-level":
        parser.error("--alpha-new applies only to --variant two-level")
    if args.variant == "two-level":
        if args.alpha_new is None:
            args.alpha_new = 0.1
        if not 0 <= args.alpha_new < args.alpha_invalid:
            parser.error("two-level penalties require 0 <= --alpha-new < --alpha-invalid")
    if args.output_dir is None:
        name = f"{args.variant}_{args.data_dir.name}" if use_flow else "sft_Video_Games"
        args.output_dir = PROJECT_ROOT / "outputs" / name

    # Prefer the project's datasets package over a separately installed HF one.
    sys.path.insert(0, str(PROJECT_ROOT))
    import pandas as pd
    from transformers import AutoTokenizer

    from datasets.language_model import RecommendationDataset, encode_catalog
    from models import CFlowerRecommender, FlowerRecommender, LLMRecommender, SFTRecommender
    from training.trainer import TrainConfig, parameter_dtype, resolve_device, resolve_precision, train_model

    try:
        device = resolve_device(args.device)
        args.precision = resolve_precision(device, args.precision)
        if args.offload_adam_gib and device.type != "cuda":
            parser.error("--offload-adam-gib requires CUDA")
        if args.cuda_graphs and device.type != "cuda":
            parser.error("--cuda-graphs requires CUDA")
    except ValueError as exc:
        parser.error(str(exc))

    examples_dir = args.examples_dir or args.data_dir / "examples"
    catalog_path = args.data_dir / "catalog.csv.gz"
    catalog_sha256 = hashlib.sha256(catalog_path.read_bytes()).hexdigest()
    catalog = pd.read_csv(catalog_path, keep_default_na=False, dtype={"asin": str, "title": str})
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=args.local_files_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    item_tokens = encode_catalog(catalog, tokenizer, max_item_tokens=args.max_item_tokens)
    flow_batch_builder = None
    answer_token_budget = None
    if use_flow:
        from training.flow_batch import FlowBatchBuilder

        train_counts = catalog.set_index("item_id")["train_count"].to_dict()
        flow_batch_builder = FlowBatchBuilder(tokenizer, item_tokens, train_counts, max_length=args.max_length,
                                              fast_sampler=args.fast_sampler, device_trie=args.device_trie,
                                              cuda_graphs=args.cuda_graphs)
        answer_token_budget = max(map(len, item_tokens.values()))
    dataset_options = {
        "item_tokens": item_tokens, "max_length": args.max_length,
        "max_item_tokens": args.max_item_tokens, "answer_token_budget": answer_token_budget,
    }
    train_dataset = RecommendationDataset(
        examples_dir / "train.jsonl.gz", catalog, tokenizer,
        max_examples=args.max_train_examples, **dataset_options,
    )
    validation_dataset = None if args.benchmark_steps else RecommendationDataset(
        examples_dir / "validation.jsonl.gz", catalog, tokenizer,
        item_groups=catalog.set_index("item_id")["item_group"].to_dict() if "item_group" in catalog else None,
        max_examples=args.max_validation_examples if args.validation_seed is None else None, **dataset_options,
    )
    if (validation_dataset is not None and args.validation_seed is not None and args.max_validation_examples is not None
            and args.max_validation_examples < len(validation_dataset)):
        import numpy as np
        indices = np.random.default_rng(args.validation_seed).choice(
            len(validation_dataset), args.max_validation_examples, replace=False,
        )
        validation_dataset.examples = [validation_dataset.examples[i] for i in sorted(indices)]
    model_classes = {
        "sft": SFTRecommender, "flower": FlowerRecommender,
        "cflower": CFlowerRecommender, "two-level": LLMRecommender,
    }
    loss_options = {"beta": args.beta, "length_weight": args.length_weight} if use_flow else {}
    if args.variant == "cflower":
        loss_options["alpha"] = args.alpha_invalid
    if args.variant == "two-level":
        loss_options.update(alpha_invalid=args.alpha_invalid, alpha_new=args.alpha_new)
    model = model_classes[args.variant].from_pretrained(
        args.model_name, local_files_only=args.local_files_only, dtype=parameter_dtype(args.precision), **loss_options,
        **({"attn_implementation": "sdpa"} if args.share_prompt or args.device_trie else {}),
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    config = TrainConfig(
        epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_grad_norm=args.max_grad_norm, warmup_ratio=args.warmup_ratio, seed=args.seed,
        num_workers=args.num_workers, log_every=args.log_every, max_steps=args.max_steps,
        tensorboard=args.tensorboard,
        device=args.device, precision=args.precision,
        gradient_checkpointing=args.gradient_checkpointing,
        offload_adam_gib=args.offload_adam_gib,
        lora=args.lora, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
        lora_targets=tuple(args.lora_targets), lora_dropout=args.lora_dropout,
        lora_last_layers=args.lora_last_layers, bucket_window=args.bucket_window,
        device_trie=args.device_trie, cuda_graphs=args.cuda_graphs,
        compile_backend=args.compile_backend if args.compile else None,
        share_prompt=args.share_prompt, fast_sampler=args.fast_sampler,
        benchmark_steps=args.benchmark_steps, benchmark_warmup=args.benchmark_warmup,
        selection_metric=args.selection_metric, num_beams=args.num_beams, save_best_only=args.save_best_only,
    )
    print(f"Training examples: {len(train_dataset):,}; validation examples: {len(validation_dataset or []):,}", flush=True)
    train_model(
        model, tokenizer, train_dataset, validation_dataset,
        output_dir=args.output_dir, config=config, flow_batch_builder=flow_batch_builder,
    )
    data_config = {
        "model_name": args.model_name, "variant": args.variant,
        "data_dir": str(args.data_dir.resolve()), "examples_dir": str(examples_dir.resolve()),
        "catalog_path": str(catalog_path.resolve()), "catalog_sha256": catalog_sha256,
        "max_length": args.max_length, "max_item_tokens": args.max_item_tokens,
        "max_train_examples": args.max_train_examples,
        "max_validation_examples": args.max_validation_examples,
        "validation_seed": args.validation_seed,
        "eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id,
    }
    if use_flow:
        data_config.update(flow_reward="normalized_train_count", answer_token_budget=answer_token_budget)
    (args.output_dir / "data_config.json").write_text(
        json.dumps(data_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Training finished. Results: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
