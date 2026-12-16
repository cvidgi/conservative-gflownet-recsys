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


def checkpoint_metadata(checkpoint):
    """Fingerprint local weights and configuration independently of the run directory."""
    root = Path(checkpoint)
    result = {}
    training = root / "training_config.json"
    if training.is_file():
        loss = json.loads(training.read_text(encoding="utf-8")).get("loss")
        if loss is not None:
            result["loss"] = loss
    files = sorted([*root.glob("*.safetensors"), *root.glob("*.bin")])
    if files:
        digest = hashlib.sha256()
        for path in [*files, *sorted(root.glob("*config.json"))]:
            digest.update(f"{path.name}:{path.stat().st_size}:".encode())
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
        result["checkpoint_sha256"] = digest.hexdigest()
    return result


def reuse_options(parser, directory):
    """Inherit decoding and sampling settings, rejecting incompatible overrides."""
    source = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    old = source["arguments"]
    if old["split"] != "test":
        raise ValueError("--reuse-beams requires a test evaluation")
    settings = {key: int(old[key]) for key in ("seed", "num_beams", "max_length", "max_item_tokens")}
    settings.update(split="test", ks=json.loads(old["ks"]), precision=old["precision"],
                    max_examples=None if old["max_examples"] == "None" else int(old["max_examples"]),
                    reserve_item_tokens=old["reserve_item_tokens"] == "True")
    parser.set_defaults(checkpoint=old["checkpoint"], **settings)
    args = parser.parse_args()
    for key, value in settings.items():
        if key != "seed" and getattr(args, key) != value:
            raise ValueError(f"--reuse-beams requires the original {key} setting")
    if not args.catalog_users:
        raise ValueError("--reuse-beams requires --catalog-users > 0 or -1")
    return args, source


def load_beams(args, source, metadata, catalog_sha256, dataset, indices, item_tokens, groups, sources):
    """Validate all cached test rows before starting the expensive catalog pass."""
    import pandas as pd

    if source["catalog_sha256"] != catalog_sha256:
        raise ValueError("Different catalog_sha256 in --reuse-beams")
    if source.get("loss") is not None and source["loss"] != metadata.get("loss"):
        raise ValueError("Different checkpoint loss in --reuse-beams")
    if source.get("checkpoint_sha256"):
        if source["checkpoint_sha256"] != metadata.get("checkpoint_sha256"):
            raise ValueError("Different checkpoint_sha256 in --reuse-beams")
    else:
        # Older reports recorded only paths. Allow moving the whole run together.
        old = source["arguments"]
        original, current = Path(old["checkpoint"]), Path(args.checkpoint).resolve()
        moved = args.reuse_beams / os.path.relpath(original, old["output_dir"])
        if current != original.resolve():
            if original.is_dir():
                digest = metadata.get("checkpoint_sha256")
                if not digest or digest != checkpoint_metadata(original).get("checkpoint_sha256"):
                    raise ValueError("Different checkpoint weights in --reuse-beams")
            elif current != moved.resolve():
                raise ValueError("Different checkpoint path in --reuse-beams")
        print("Warning: old test has no checkpoint hash. Verify that its weights are unchanged.", file=sys.stderr)

    tokens_path = args.reuse_beams / "catalog_tokens.csv.gz"
    if tokens_path.is_file():
        tokens = pd.read_csv(tokens_path).set_index("item_id", verify_integrity=True)["token_ids"]
        if len(tokens) != len(item_tokens) or any(
                item_tokens.get(item) != tuple(json.loads(path)) for item, path in tokens.items()):
            raise ValueError("Different tokenized catalog in --reuse-beams")
    frame = pd.read_csv(args.reuse_beams / "examples.csv", keep_default_na=False)
    frame = frame.set_index("example_index", verify_integrity=True).sort_index()
    if frame.index.tolist() != indices or source["examples"] != len(indices):
        raise ValueError("Different test examples in --reuse-beams")
    if not {"free_item_ids", "constrained_item_ids"}.issubset(frame):
        raise ValueError("--reuse-beams requires free_item_ids and constrained_item_ids in examples.csv")
    rows = frame.to_dict("records")
    prompts = hashlib.sha256()
    for position, row in enumerate(rows):
        example = dataset.examples[position]
        target = example["target_item_id"]
        if (row["user_id"], row["target_item_id"], row["target_group"], row["cold_source"]) != (
                example["user_id"], target, groups[target], sources[target]):
            raise ValueError(f"Different test example at index {indices[position]}")
        row["prompt_ids"] = dataset[position]["prompt_ids"]
        prompts.update(json.dumps(row["prompt_ids"]).encode("ascii"))
        for mode in ("free", "constrained"):
            items = json.loads(row[f"{mode}_item_ids"])
            if (not isinstance(items, list) or len(items) != max(args.ks)
                    or items.count(None) != row[f"{mode}_invalid"]
                    or any(v is not None and (type(v) is not int or v not in item_tokens) for v in items)):
                raise ValueError(f"Invalid cached {mode}_item_ids at index {indices[position]}")
            row[f"{mode}_item_ids"] = items
    if prompts.hexdigest() != source["prompts_sha256"]:
        raise ValueError("Different prompts_sha256 in --reuse-beams")
    return rows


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
        description="Evaluate one checkpoint with free and constrained beam search, "
                    "ARP and optional catalog ranking. Save token paths on test for H4.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data/processed/amazon2018/Video_Games")
    parser.add_argument("--examples-dir", type=Path, help="Defaults to <data-dir>/examples.")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reuse-beams", type=Path,
                        help="Reuse saved test lists and decoding settings. Only score the selected catalog users.")
    parser.add_argument("--tensorboard-dir", type=Path,
                        help="Write final metrics for the selected checkpoint to this TensorBoard run.")
    parser.add_argument("--max-examples", type=int, help="Seeded random subsample of the split.")
    parser.add_argument("--catalog-users", type=int, default=100,
                        help="Users ranked against the whole catalog (-1 for all, 0 to skip).")
    parser.add_argument("--catalog-arp", action="store_true",
                        help="Also compute ARP for exact catalog top-K. Scores every item for selected users.")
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
    if args.reuse_beams:
        try:
            args, source = reuse_options(parser, args.reuse_beams)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            parser.error(f"Cannot reuse test: {exc}")
    if args.tensorboard_dir is not None and find_spec("tensorboard") is None:
        parser.error("TensorBoard logging requires python -m pip install -r requirements.txt")
    k = max(args.ks)
    if min(args.ks) < 1 or args.batch_size < 1 or (args.max_examples is not None and args.max_examples < 1):
        parser.error("--ks, --batch-size and --max-examples must be positive")
    if args.num_beams < k:
        parser.error("--num-beams must be at least max(--ks)")
    if args.catalog_users < -1 or args.catalog_chunk_size < 1:
        parser.error("Use --catalog-users >= -1 and a positive --catalog-chunk-size")
    if args.catalog_arp and not args.catalog_users:
        parser.error("--catalog-arp requires --catalog-users > 0 or -1")

    sys.path.insert(0, str(PROJECT_ROOT))
    import numpy as np
    import pandas as pd
    import torch
    from tqdm import tqdm
    from transformers import AutoTokenizer, GenerationConfig

    from datasets.language_model import RecommendationCollator, RecommendationDataset, encode_catalog
    from decoding import beam_recommend, build_trie, score_catalog
    from decoding.catalog import catalog_rank_at_k
    from metrics import arp_metrics, list_rank, rank_metrics
    from models.adapters import load_for_evaluation
    from training import resolve_device

    examples_dir = args.examples_dir or args.data_dir / "examples"
    catalog_path = args.data_dir / "catalog.csv.gz"
    catalog_sha256 = hashlib.sha256(catalog_path.read_bytes()).hexdigest()
    catalog = pd.read_csv(catalog_path, keep_default_na=False, dtype={"asin": str, "title": str})
    if ("train_count" not in catalog or not pd.api.types.is_integer_dtype(catalog["train_count"])
            or catalog["train_count"].lt(0).any()):
        parser.error("ARP requires nonnegative integer train_count values in catalog.csv.gz")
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
    if args.catalog_arp:
        item_index = {item_by_path[path]: i for i, path in enumerate(paths)}
    by_item = catalog.set_index("item_id")
    groups = by_item["item_group"].to_dict()
    sources = by_item["cold_source"].to_dict()
    train_counts = by_item["train_count"].to_dict()

    def recommendation_metrics(mode, rank, items=None):
        values = rank_metrics(rank, args.ks)
        if items is not None:
            values.update(arp_metrics(items, train_counts, args.ks))
            values["item_ids"] = json.dumps(items, separators=(",", ":"))
        return {f"{mode}_{name}": value for name, value in values.items()}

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
    metadata = checkpoint_metadata(args.checkpoint)
    cached = None
    if args.reuse_beams:
        try:
            cached = load_beams(args, source, metadata, catalog_sha256, dataset, indices, item_tokens, groups, sources)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            parser.error(f"Cannot reuse test: {exc}")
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
        if cached is not None:
            encoded = cached[start:positions.stop]
            lists = {mode: [row[f"{mode}_item_ids"] for row in encoded] for mode in modes}
        else:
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
                record.update(recommendation_metrics(mode, list_rank(items, target), items))
                for cutoff in args.ks:
                    recommended[mode][cutoff].update(item for item in items[:cutoff] if item is not None)
            if example["user_id"] in catalog_users:
                if cached is not None and not args.catalog_arp and encoded[row].get(f"catalog_hr@{k}", "") != "":
                    for metric in ("hr", "ndcg"):
                        for cutoff in args.ks:
                            key = f"catalog_{metric}@{cutoff}"
                            record[key] = float(encoded[row][key])
                    records.append(record)
                    continue
                prompt = encoded[row]["prompt_ids"]
                top_items = None
                if args.catalog_arp:
                    scores = score_catalog(model.backbone, prompt, paths, chunk_size=args.catalog_chunk_size)
                    rank = int((scores > scores[item_index[target]]).sum()) + 1
                    top = scores.argsort(descending=True, stable=True)[:k].tolist()
                    top_items = [item_by_path[paths[i]] for i in top]
                else:
                    # Preserve early stopping when only the target's rank is needed.
                    probes = [item_tokens[item] for mode in modes for item in lists[mode][row] if item is not None]
                    rank = catalog_rank_at_k(model.backbone, prompt, paths, item_tokens[target], probes,
                                             k=k, chunk_size=args.catalog_chunk_size)
                record.update(recommendation_metrics("catalog", rank, top_items))
            records.append(record)
        if batches.disable or not sys.stdout.isatty():
            print(f"{len(records):,}/{len(dataset):,} examples", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    frame = pd.DataFrame(records)
    frame.to_csv(args.output_dir / "examples.csv", index=False)
    if args.split == "test":
        # H4 needs the entire trie, including items never recommended by this model.
        tokens = catalog[["item_id", "train_count", "item_group"]].copy()
        tokens["token_ids"] = [json.dumps(item_tokens[item], separators=(",", ":")) for item in tokens["item_id"]]
        tokens.to_csv(args.output_dir / "catalog_tokens.csv.gz", index=False,
                      compression={"method": "gzip", "mtime": 0})
    summary = summarize(frame, catalog, recommended)
    summary.update(metadata)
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
