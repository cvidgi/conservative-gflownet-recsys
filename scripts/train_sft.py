#!/usr/bin/env python3
"""Train the SFT recommender on prepared history -> next-item examples."""

import argparse
import json
import os
from pathlib import Path
import sys


os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(
        description="Train SFT; evaluation uses validation examples, never test.",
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
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "outputs/sft_Video_Games",
    )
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
    parser.add_argument("--precision", choices=("auto", "float32", "bfloat16"), default="auto")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    args = parser.parse_args()

    # Prefer the project's datasets package over a separately installed HF one.
    sys.path.insert(0, str(PROJECT_ROOT))
    import pandas as pd
    import torch
    from transformers import AutoTokenizer

    from datasets.language_model import RecommendationDataset, encode_catalog
    from models import SFTRecommender
    from training.trainer import TrainConfig, train_model

    examples_dir = args.examples_dir or args.data_dir / "examples"
    catalog_path = args.data_dir / "catalog.csv.gz"
    catalog = pd.read_csv(catalog_path, keep_default_na=False, dtype={"asin": str, "title": str})
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=args.local_files_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    item_tokens = encode_catalog(catalog, tokenizer, max_item_tokens=args.max_item_tokens)
    dataset_options = {
        "item_tokens": item_tokens, "max_length": args.max_length,
        "max_item_tokens": args.max_item_tokens,
    }
    train_dataset = RecommendationDataset(
        examples_dir / "train.jsonl.gz", catalog, tokenizer,
        max_examples=args.max_train_examples, **dataset_options,
    )
    validation_dataset = RecommendationDataset(
        examples_dir / "validation.jsonl.gz", catalog, tokenizer,
        max_examples=args.max_validation_examples, **dataset_options,
    )
    model = SFTRecommender.from_pretrained(
        args.model_name, local_files_only=args.local_files_only, dtype=torch.float32,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    config = TrainConfig(
        epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_grad_norm=args.max_grad_norm, warmup_ratio=args.warmup_ratio, seed=args.seed,
        num_workers=args.num_workers, log_every=args.log_every, max_steps=args.max_steps,
        device=args.device, precision=args.precision,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    print(f"Training examples: {len(train_dataset):,}; validation examples: {len(validation_dataset):,}", flush=True)
    train_model(
        model, tokenizer, train_dataset, validation_dataset,
        output_dir=args.output_dir, config=config,
    )
    data_config = {
        "model_name": args.model_name, "variant": "sft",
        "data_dir": str(args.data_dir.resolve()), "examples_dir": str(examples_dir.resolve()),
        "catalog_path": str(catalog_path.resolve()),
        "max_length": args.max_length, "max_item_tokens": args.max_item_tokens,
        "max_train_examples": args.max_train_examples,
        "max_validation_examples": args.max_validation_examples,
        "eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id,
    }
    (args.output_dir / "data_config.json").write_text(
        json.dumps(data_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Training finished. Results: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
