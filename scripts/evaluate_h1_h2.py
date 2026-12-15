#!/usr/bin/env python3
import argparse
import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys


os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def summarize(frame, catalog, recommended):
    """Coverage counts items from each slice recommended across all evaluated prompts."""
    columns = [column for column in frame if "@" in column]
    k = max(recommended["free"])

    def stats(rows, items):
        ids = set(items["item_id"])
        return {
            "examples": len(rows), "users": rows["user_id"].nunique(),
            "means": rows[columns].mean().dropna().to_dict(),
            "counts": rows[columns].count().to_dict(),
            "invalid_rate": {mode: rows[f"{mode}_invalid"].sum() / (len(rows) * k) for mode in recommended},
            "coverage": {f"{mode}@{cutoff}": len(predicted & ids) / len(ids)
                         for mode, lists in recommended.items() for cutoff, predicted in lists.items()},
        }

    summary = stats(frame, catalog)
    summary["slices"] = {}
    for group, rows in frame.groupby("target_group"):
        items = catalog[catalog["item_group"].eq(group)]
        result = stats(rows, items)
        if group.startswith("cold_"):
            result["by_cold_source"] = {
                source: stats(subset, items[items["cold_source"].eq(source)])
                for source, subset in rows.groupby("cold_source")
            }
        summary["slices"][group] = result
    summary["by_target_group"] = {name: result["means"] for name, result in summary["slices"].items()}
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="H1-H3 for one checkpoint: free and catalog-constrained beam search "
                    "plus exact full-catalog metrics for selected users.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data/processed/amazon2018/Video_Games")
    parser.add_argument("--examples-dir", type=Path, help="Defaults to <data-dir>/examples.")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tensorboard-dir", type=Path,
                        help="Write final metrics for the selected checkpoint to this TensorBoard run.")
    parser.add_argument("--max-examples", type=int, help="Seeded random subsample of the split.")
    parser.add_argument("--catalog-users", type=int, default=100,
                        help="Users ranked against the whole catalog (-1 for all, 0 to skip).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ks", type=int, nargs="+", default=[5, 10])
    parser.add_argument("--num-beams", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-item-tokens", type=int, default=128)
    parser.add_argument("--reserve-item-tokens", action="store_true",
                        help="Reserve the longest catalog title for every prompt, as in Flow training.")
    parser.add_argument("--catalog-chunk-size", type=int, default=32)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:N or mps.")
    parser.add_argument("--precision", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if args.tensorboard_dir is not None and find_spec("tensorboard") is None:
        parser.error("TensorBoard logging requires python -m pip install -r requirements.txt")
    k = max(args.ks)
    if min(args.ks) < 1 or args.batch_size < 1 or (args.max_examples is not None and args.max_examples < 1):
        parser.error("--ks, --batch-size and --max-examples must be positive")
    if args.num_beams < k:
        parser.error("--num-beams must be at least max(--ks)")
    if args.catalog_users < -1 or args.catalog_chunk_size < 1:
        parser.error("Use --catalog-users >= -1 and a positive --catalog-chunk-size")

    sys.path.insert(0, str(PROJECT_ROOT))
    import numpy as np
    import pandas as pd
    import torch
    from tqdm import tqdm
    from transformers import AutoTokenizer, GenerationConfig

    from datasets.language_model import RecommendationCollator, RecommendationDataset, encode_catalog
    from decoding import beam_recommend, build_trie
    from decoding.catalog import catalog_rank_at_k
    from metrics import list_rank, rank_metrics
    from models.adapters import load_for_evaluation
    from training import resolve_device

    examples_dir = args.examples_dir or args.data_dir / "examples"
    catalog_path = args.data_dir / "catalog.csv.gz"
    catalog_sha256 = hashlib.sha256(catalog_path.read_bytes()).hexdigest()
    catalog = pd.read_csv(catalog_path, keep_default_na=False, dtype={"asin": str, "title": str})
    if "cold_source" not in catalog:
        catalog["cold_source"] = np.where(catalog["item_group"].str.startswith("cold_"), "natural", "")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=args.local_files_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos, pad = tokenizer.eos_token_id, tokenizer.pad_token_id
    item_tokens = encode_catalog(catalog, tokenizer, max_item_tokens=args.max_item_tokens)
    paths = list(item_tokens.values())
    item_by_path = {path: item for item, path in item_tokens.items()}
    trie = build_trie(paths)
    if args.catalog_users:
        paths.sort(key=len)
    groups = catalog.set_index("item_id")["item_group"].to_dict()
    sources = catalog.set_index("item_id")["cold_source"].to_dict()

    dataset = RecommendationDataset(
        examples_dir / f"{args.split}.jsonl.gz", catalog, tokenizer, item_tokens=item_tokens,
        max_length=args.max_length, max_item_tokens=args.max_item_tokens,
        answer_token_budget=max(map(len, paths)) if args.reserve_item_tokens else None,
    )
    rng = np.random.default_rng(args.seed)
    if not len(dataset):
        parser.error(f"Empty {args.split} split")
    indices = list(range(len(dataset)))
    if args.max_examples is not None and args.max_examples < len(dataset):
        indices = sorted(rng.choice(len(dataset), args.max_examples, replace=False).tolist())
        dataset.examples = [dataset.examples[index] for index in indices]
    users = sorted({example["user_id"] for example in dataset.examples})
    catalog_users = (set(users) if args.catalog_users == -1 else
                     set(rng.choice(users, min(args.catalog_users, len(users)), replace=False).tolist()))

    device = resolve_device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Check your PyTorch CUDA build and GPU driver.")
    if args.output_dir.exists():
        parser.error(f"{args.output_dir} already exists. Choose a new --output-dir.")
    model = load_for_evaluation(
        args.checkpoint, local_files_only=args.local_files_only, dtype=getattr(torch, args.precision),
    ).to(device)
    model.backbone.generation_config = GenerationConfig(eos_token_id=eos, pad_token_id=pad)
    collator = RecommendationCollator(tokenizer)
    options = {"k": k, "num_beams": args.num_beams, "max_new_tokens": max(map(len, paths)),
               "eos_token_id": eos, "pad_token_id": pad}
    modes = ("free", "constrained")
    recommended = {mode: {cutoff: set() for cutoff in args.ks} for mode in modes}
    records = []
    prompts = hashlib.sha256()
    print(f"Examples: {len(dataset):,}; catalog items: {len(paths):,}; "
          f"catalog-ranked users: {len(catalog_users):,}; device: {device}", flush=True)
    batches = tqdm(range(0, len(dataset), args.batch_size), desc=f"Evaluate {args.split}",
                   unit="batch", dynamic_ncols=True, disable=None)
    for start in batches:
        positions = range(start, min(start + args.batch_size, len(dataset)))
        encoded = [dataset[position] for position in positions]
        batch = collator(encoded)
        prompt_ids = batch["prompt_input_ids"].to(device)
        prompt_mask = batch["prompt_attention_mask"].to(device)
        lists = {
            "free": beam_recommend(model, prompt_ids, prompt_mask, item_by_path, **options),
            "constrained": beam_recommend(model, prompt_ids, prompt_mask, item_by_path, trie=trie, **options),
        }
        for row, position in enumerate(positions):
            example = dataset.examples[position]
            prompts.update(json.dumps(encoded[row]["prompt_ids"]).encode("ascii"))
            target = example["target_item_id"]
            record = {"example_index": indices[position], "user_id": example["user_id"],
                      "target_item_id": target, "target_group": groups[target], "cold_source": sources[target]}
            for mode in modes:
                items = lists[mode][row]
                record[f"{mode}_invalid"] = items.count(None)
                record.update({f"{mode}_{name}": value
                               for name, value in rank_metrics(list_rank(items, target), args.ks).items()})
                for cutoff in args.ks:
                    recommended[mode][cutoff].update(item for item in items[:cutoff] if item is not None)
            if example["user_id"] in catalog_users:
                probes = [item_tokens[item] for mode in modes for item in lists[mode][row] if item is not None]
                rank = catalog_rank_at_k(model.backbone, encoded[row]["prompt_ids"], paths,
                                         item_tokens[target], probes, k=k, chunk_size=args.catalog_chunk_size)
                record.update({f"catalog_{name}": value for name, value in rank_metrics(rank, args.ks).items()})
            records.append(record)
        if batches.disable or not sys.stdout.isatty():
            print(f"{len(records):,}/{len(dataset):,} examples", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    frame = pd.DataFrame(records)
    frame.to_csv(args.output_dir / "examples.csv", index=False)
    summary = summarize(frame, catalog, recommended)
    summary["catalog_sha256"] = catalog_sha256
    summary["prompts_sha256"] = prompts.hexdigest()
    summary["arguments"] = {name: str(value) for name, value in vars(args).items()}
    text = json.dumps(summary, ensure_ascii=False, indent=2, default=float, allow_nan=False)
    (args.output_dir / "summary.json").write_text(text + "\n", encoding="utf-8")
    if args.tensorboard_dir is not None:
        from training.events import checkpoint_step, log_evaluation, open_writer

        with open_writer(args.tensorboard_dir) as writer:
            log_evaluation(writer, summary, args.split, checkpoint_step(args.checkpoint))
    print(text, flush=True)


if __name__ == "__main__":
    main()
