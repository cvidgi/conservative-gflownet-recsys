"""A shared PyTorch training loop; Flow batches are supplied by a callback."""

import json
import math
import random
import sys
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from time import monotonic
from typing import Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.language_model import RecommendationCollator, UpdateCollator
from decoding import beam_recommend, build_trie
from metrics import list_rank, rank_metrics
from . import events
from .benchmark import StepProfiler
from .bucketing import LengthBucketBatchSampler


@dataclass
class TrainConfig:
    epochs: int = 3
    batch_size: int = 4
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    gradient_accumulation_steps: int = 4
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.03
    seed: int = 42
    num_workers: int = 0
    log_every: int = 10
    max_steps: Optional[int] = None
    device: str = "auto"
    precision: str = "auto"
    gradient_checkpointing: bool = False
    selection_metric: str = "ce"
    num_beams: int = 10
    save_best_only: bool = False
    offload_adam_gib: float = 0.0
    lora: bool = False
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_targets: tuple = ("q_proj", "v_proj")
    lora_dropout: float = 0.0
    lora_last_layers: Optional[int] = None
    bucket_window: int = 0
    device_trie: bool = False
    cuda_graphs: bool = False
    share_prompt: bool = False
    fast_sampler: bool = False
    compile_backend: Optional[str] = None
    benchmark_steps: Optional[int] = None
    benchmark_warmup: int = 3
    tensorboard: bool = False


def resolve_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def resolve_precision(device, precision):
    """Keep AMP with FP32 weights distinct from native BF16 training."""
    bf16_available = False
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Check your PyTorch CUDA build and GPU driver.")
        with torch.cuda.device(device):
            bf16_available = torch.cuda.is_bf16_supported(including_emulation=False)
    if precision == "auto":
        return "bfloat16" if bf16_available else "float32"
    if device.type == "cpu" and precision == "full-bf16":
        return precision
    if precision == "float16":
        if device.type != "cuda":
            raise ValueError("Mixed FP16 training requires CUDA")
        return precision
    if precision not in ("float32", "bfloat16", "full-bf16"):
        raise ValueError(f"Unknown precision: {precision}")
    if precision != "float32" and not bf16_available:
        raise ValueError(f"{precision} requires a CUDA device with native BF16 support")
    return precision


def parameter_dtype(precision):
    return torch.bfloat16 if precision == "full-bf16" else torch.float32


def _autocast(device, precision, *, cache_enabled=None):
    if precision == "float16":
        return torch.autocast(device_type=device.type, dtype=torch.float16, cache_enabled=cache_enabled)
    if precision == "bfloat16" or (precision == "full-bf16" and device.type == "cuda"):
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16, cache_enabled=cache_enabled)
    return nullcontext()


def _to_device(batch, device):
    return {name: value.to(device, non_blocking=device.type == "cuda") for name, value in batch.items()}


@torch.no_grad()
def evaluate_sft(model, loader, device, precision="float32"):
    """Token-weighted answer CE, also usable for a Flow model without sampling."""
    previous_mode = model.training
    model.eval()
    loss_sum, token_count = 0.0, 0
    try:
        for batch in tqdm(loader, desc="Validation CE", unit="batch", dynamic_ncols=True, disable=None):
            tokens = (batch["labels"][:, 1:] != -100).sum().item()
            batch = _to_device(batch, device)
            with _autocast(device, precision):
                loss = model(batch["input_ids"], attention_mask=batch["attention_mask"],
                             labels=batch["labels"], loss_only=True)["sft_loss"]
            loss_sum += loss.detach() * tokens
            token_count += tokens
    finally:
        model.train(previous_mode)
    if token_count == 0:
        raise ValueError("Validation contains no supervised answer tokens")
    return loss_sum.item() / token_count


@torch.no_grad()
def evaluate_ndcg10(model, loader, device, tokenizer, num_beams, trie=None, *, metrics=None):
    """Return overall constrained NDCG and optionally record HR and target-group metrics."""
    from transformers import GenerationConfig

    dataset = loader.dataset
    items = {path: item for item, path in dataset.item_tokens.items()}
    if trie is None:
        trie = build_trie(items)
    max_tokens = max(map(len, items))
    eos, pad = tokenizer.eos_token_id, tokenizer.pad_token_id
    training = model.training
    previous_config = model.backbone.generation_config
    model.eval()
    total, hits, count = 0.0, 0.0, 0
    item_groups = getattr(dataset, "item_groups", None)
    slices = {"warm": Counter(), "cold_validation": Counter()}
    try:
        # Match the standalone evaluator, including its neutral generation settings.
        model.backbone.generation_config = GenerationConfig(eos_token_id=eos, pad_token_id=pad)
        for batch in tqdm(loader, desc="Validation NDCG@10", unit="batch", dynamic_ncols=True, disable=None):
            recommendations = beam_recommend(
                model, batch["prompt_input_ids"].to(device), batch["prompt_attention_mask"].to(device),
                items, k=10, num_beams=num_beams, max_new_tokens=max_tokens,
                eos_token_id=eos, pad_token_id=pad, trie=trie,
            )
            for row in recommendations:
                target = dataset.examples[count]["target_item_id"]
                scores = rank_metrics(list_rank(row, target), [10])
                total += scores["ndcg@10"]
                hits += scores["hr@10"]
                if metrics is not None and item_groups is not None:
                    group = slices.get(item_groups.get(target))
                    if group is not None:
                        group.update(scores)
                        group["count"] += 1
                count += 1
    finally:
        model.backbone.generation_config = previous_config
        model.train(training)
    if not count:
        raise ValueError("Cannot select by NDCG@10 on empty validation data")
    if metrics is not None:
        metrics["validation_constrained_hr@10"] = hits / count
        for key, name in (("warm", "warm"), ("cold_validation", "cold")):
            group = slices[key]
            if group["count"]:
                for metric in ("ndcg@10", "hr@10"):
                    metrics[f"validation_{name}_constrained_{metric}"] = group[metric] / group["count"]
    return total / count


def _save_checkpoint(directory, model, tokenizer, optimizer, scheduler, config, epoch, global_step, generator, scaler):
    directory.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(directory, **({"save_embedding_layers": False} if config.lora else {}))
    tokenizer.save_pretrained(directory)
    metadata = {
        "model_class": type(model).__name__, "training": asdict(config),
        "epoch": epoch, "global_step": global_step,
        "loss": {name: getattr(model, name) for name in ("beta", "alpha_invalid", "alpha_new", "length_weight")},
    }
    (directory / "training_config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if config.save_best_only:
        return
    torch.save({
        "epoch": epoch, "global_step": global_step,
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "loader_rng": generator.get_state(),
    }, directory / "training_state.pt")


def _training_postfix(stats, width):
    """Reuse logged values so progress updates never synchronize the GPU."""
    fields = [f"sft={stats['sft_loss']:.3g}"]
    if stats["flow_loss"] is not None:
        fields.append(f"flow={stats['flow_loss']:.3g}")
    if "peak_allocated_gib" in stats:
        fields.append(f"peak={stats['peak_allocated_gib']:.1f}GiB")
    # Leave room for the step counter, speed and ETA on narrow terminals.
    while fields and width and len(" ".join(fields)) + 60 > width:
        fields.pop()
    return " ".join(fields)


def _memory_stats(device):
    if device.type != "cuda":
        return {}
    return {
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
    }


def _weight_sample(parameters):
    # Small BF16 updates can round to zero. Sample matrix rows without a full model copy.
    matrices = [p for p in parameters if p.ndim == 2]
    if not matrices:
        return parameters[0].detach().flatten()[:256].clone()
    return torch.cat([p.detach()[p.shape[0] // 2, :256] for p in matrices[::4]])


def _adam_offload_parameters(parameters, gib):
    """Pick whole moment pairs, largest first to minimize the number of transfers."""
    if not 0 <= gib < math.inf:
        raise ValueError("offload_adam_gib must be finite and nonnegative")
    if not gib:
        return []
    selected, remaining = [], gib * 2**30
    for p in sorted(parameters, key=lambda p: p.nbytes, reverse=True):
        selected.append(p)
        remaining -= 2 * p.nbytes
        if remaining <= 0:
            break
    return selected


def _move_adam_moments(optimizer, parameters, *, to_cpu):
    """Move AdamW's moments only. The fused optimizer keeps its step counter on the GPU."""
    size = 0
    for p in parameters:
        state = optimizer.state.get(p)
        if not state:  # AdamW initializes state lazily on the first update.
            continue
        for key in ("exp_avg", "exp_avg_sq"):
            state[key] = state[key].to("cpu" if to_cpu else p.device)
            size += state[key].nbytes
    return size


def train_model(
    model, tokenizer, train_dataset, validation_dataset=None, *, output_dir,
    config=None, flow_batch_builder=None,
):
    """Train SFT, or SFT + Flow when a trajectory builder is provided.

    flow_batch_builder(model, device_batch) must return a device-aligned
    FlowBatch. It is called only for training with beta > 0. Sampling, rewards
    and masks belong to that builder; no logged answers are substituted for it.

    SFT gradients are weighted by answer-token counts across each accumulation
    group, including a short final group. The Flow term averages trajectories
    by example, including a short final microbatch.
    Select by answer CE or by constrained validation NDCG@10. save_best_only
    skips the last checkpoint and optimizer state for disk-limited sweeps.
    """
    config = config or TrainConfig()
    if (min(config.epochs, config.batch_size, config.gradient_accumulation_steps, config.log_every) < 1
            or len(train_dataset) == 0 or (config.max_steps is not None and config.max_steps < 1)):
        raise ValueError("Use a nonempty training set and positive epoch, batch and step counts")
    if model.beta > 0 and flow_batch_builder is None:
        raise ValueError("Flow training requires flow_batch_builder; use SFT until it is provided")
    if config.selection_metric not in ("ce", "ndcg@10"):
        raise ValueError("selection_metric must be ce or ndcg@10")
    if not config.benchmark_steps and config.selection_metric == "ndcg@10" and (
            not validation_dataset or config.num_beams < 10):
        raise ValueError("NDCG@10 requires validation data and at least 10 beams")
    updates_per_epoch = math.ceil(len(train_dataset) / (config.batch_size * config.gradient_accumulation_steps))
    total_steps = config.epochs * updates_per_epoch
    if config.benchmark_steps is not None:
        if (config.benchmark_steps < 1 or config.benchmark_warmup < 0 or config.max_steps is not None
                or config.benchmark_steps + config.benchmark_warmup > total_steps):
            raise ValueError("Benchmark needs enough steps for warmup + measurements, without --max-steps")
        total_steps = config.benchmark_steps + config.benchmark_warmup
    if config.max_steps is not None:
        total_steps = min(total_steps, config.max_steps)
    device = resolve_device(config.device)
    precision = resolve_precision(device, config.precision)
    if config.offload_adam_gib and device.type != "cuda":
        raise ValueError("AdamW CPU offload requires training on CUDA")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    model.to(device=device, dtype=parameter_dtype(precision))
    if config.lora:
        from models.adapters import apply_lora

        apply_lora(model, rank=config.lora_rank, alpha=config.lora_alpha,
                   targets=config.lora_targets, dropout=config.lora_dropout, last_layers=config.lora_last_layers)
    if config.gradient_checkpointing:
        # With a frozen embedding layer the reentrant variant loses adapter gradients.
        model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if config.share_prompt or config.compile_backend:
        model.configure_training(share_prompt=config.share_prompt, compile_backend=config.compile_backend)
    collator = RecommendationCollator(tokenizer)
    grouped = config.fast_sampler and model.beta > 0
    train_collator = UpdateCollator(collator, config.batch_size) if grouped else collator
    loader_options = dict(num_workers=config.num_workers, pin_memory=device.type == "cuda",
                          persistent_workers=config.num_workers > 0)
    loader_batch = config.batch_size * (config.gradient_accumulation_steps if grouped else 1)
    if config.bucket_window:
        if not grouped:
            raise ValueError("Length bucketing requires grouped sampling")
        batches = LengthBucketBatchSampler(train_dataset, batch_size=loader_batch,
                                           window_size=config.bucket_window, generator=generator)
        batching = dict(batch_sampler=batches)
    else:
        batching = dict(batch_size=loader_batch, shuffle=True)
    train_loader = DataLoader(train_dataset, collate_fn=train_collator, generator=generator,
                              **batching, **loader_options)
    validation_loader = None
    if validation_dataset is not None:
        validation_loader = DataLoader(
            validation_dataset, batch_size=config.batch_size, shuffle=False,
            collate_fn=collator, **loader_options,
        )
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    offload = _adam_offload_parameters(parameters, config.offload_adam_gib)
    # Full BF16 keeps the parameters, gradients and both Adam moments in BF16.
    # The fused CUDA update avoids a model-sized list of temporary tensors.
    adam_options = {"foreach": False, "fused": True} if device.type == "cuda" or precision == "full-bf16" else {}
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=config.weight_decay,
                                  **adam_options)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "float16")
    warmup_steps = int(total_steps * config.warmup_ratio)

    def lr_scale(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    history, global_step, best_score = [], 0, -math.inf
    trainable = sum(p.numel() for p in parameters)
    print(f"Trainable parameters: {trainable:,} / {sum(p.numel() for p in model.parameters()):,}, "
          f"LoRA={config.lora}, compile={config.compile_backend}, "
          f"fast_sampler={grouped}, share_prompt={config.share_prompt}, bucket_window={config.bucket_window}, "
          f"device_trie={config.device_trie}, cuda_graphs={config.cuda_graphs}", flush=True)
    print(f"Training on {device}, precision={precision}, base={parameter_dtype(precision)}, "
          f"trainable={parameters[0].dtype}, "
          f"batch={config.batch_size}, accumulation={config.gradient_accumulation_steps}, "
          f"checkpointing={config.gradient_checkpointing}, optimizer steps={total_steps}, "
          f"AdamW offload target={config.offload_adam_gib:g} GiB", flush=True)
    log_dir = output_dir / "tensorboard" if config.tensorboard and not config.benchmark_steps else None
    with events.open_writer(log_dir) as writer:
        started = monotonic()
        benchmark = StepProfiler(device) if config.benchmark_steps else None
        for epoch in range(1, config.epochs + 1):
            model.train()
            iterator = iter(train_loader)
            sft_sum, answer_tokens, flow_sum, flow_examples = 0.0, 0, 0.0, 0
            epoch_steps = min(updates_per_epoch, total_steps - global_step)
            window = events.TrainingWindow() if writer is not None else None
            with tqdm(total=epoch_steps, desc=f"Epoch {epoch}/{config.epochs}", unit="step",
                      dynamic_ncols=True, mininterval=0.5, miniters=1,
                      disable=True if benchmark else None) as progress:
                while True:
                    profiler = benchmark if global_step >= config.benchmark_warmup else None
                    if profiler:
                        profiler.start()
                    group = next(iterator, None) if grouped else list(islice(iterator, config.gradient_accumulation_steps))
                    if not group:
                        break
                    token_counts = [(batch["labels"][:, 1:] != -100).sum().item() for batch in group]
                    group_tokens = sum(token_counts)
                    group_size = sum(batch["input_ids"].size(0) for batch in group)
                    optimizer.zero_grad(set_to_none=True)
                    if profiler:
                        profiler.mark("data")
                    if grouped:
                        # Graph replay must recast the current FP32 adapters each step.
                        with _autocast(device, precision, cache_enabled=False if config.cuda_graphs else None):
                            paths = flow_batch_builder.sample_group(model, group, device)
                        if profiler:
                            profiler.mark("sampling")
                    for i, (batch, tokens) in enumerate(zip(group, token_counts)):
                        batch_size = batch["input_ids"].size(0)
                        kwargs = {}
                        if config.share_prompt:
                            kwargs["supervised"] = batch["labels"][:, 1:].ne(-100).nonzero().to(device, non_blocking=True)
                        batch = _to_device(batch, device)
                        if profiler:
                            profiler.mark("data")
                        flow_batch = None
                        if model.beta > 0:
                            if grouped:
                                flow_batch = flow_batch_builder(model, batch, paths=paths[i])
                            elif profiler:
                                flow_batch = flow_batch_builder(model, batch, profiler=profiler)
                            else:
                                flow_batch = flow_batch_builder(model, batch)
                            if not model.training:
                                model.train()
                            if profiler:
                                profiler.mark("flow_batch")
                        with _autocast(device, precision):
                            output = model(
                                batch["input_ids"], attention_mask=batch["attention_mask"],
                                labels=batch["labels"], flow_batch=flow_batch, loss_only=True, **kwargs,
                            )
                            loss = output["sft_loss"] * (tokens / group_tokens)
                            if output["flow_loss"] is not None:
                                loss = loss + model.beta * output["flow_loss"] * (batch_size / group_size)
                        if profiler:
                            profiler.mark("forward_loss")
                        scaler.scale(loss).backward()
                        sft_sum += output["sft_loss"].detach() * tokens
                        answer_tokens += tokens
                        if output["flow_loss"] is not None:
                            flow_sum += output["flow_loss"].detach() * batch_size
                            flow_examples += batch_size
                        del output, loss, batch, flow_batch
                        if profiler:
                            profiler.mark("backward")
                    scaler.unscale_(optimizer)
                    norm = torch.nn.utils.clip_grad_norm_(parameters, config.max_grad_norm,
                                                          error_if_nonfinite=not scaler.is_enabled())
                    log_step = (global_step < 2 or (global_step + 1) % config.log_every == 0
                                or global_step + 1 == total_steps)
                    sample = _weight_sample(parameters) if log_step and parameters[0].dtype == torch.bfloat16 else None
                    lr = optimizer.param_groups[0]["lr"]
                    previous_scale = scaler.get_scale()
                    # Keep moments off the GPU throughout all accumulation microbatches.
                    # Only the update needs them, after backward has freed its temporaries.
                    if offload:
                        _move_adam_moments(optimizer, offload, to_cpu=False)
                    scaler.step(optimizer)
                    if offload:
                        offloaded_bytes = _move_adam_moments(optimizer, offload, to_cpu=True)
                    scaler.update()
                    if scaler.get_scale() < previous_scale:
                        tqdm.write("FP16 overflow: skipped update and reduced loss scale")
                        continue
                    scheduler.step()
                    global_step += 1
                    if profiler:
                        profiler.finish(group_size)
                    if window is not None:
                        window.examples += group_size
                    if log_step:
                        stats = {
                            "epoch": epoch, "step": global_step, "lr": lr, "grad_norm": norm.item(),
                            "sft_loss": sft_sum.item() / answer_tokens,
                            "flow_loss": flow_sum.item() / flow_examples if flow_examples else None,
                            "elapsed_seconds": round(monotonic() - started, 2), **_memory_stats(device),
                        }
                        if sample is not None:
                            stats["sample_changed_fraction"] = (_weight_sample(parameters) != sample).float().mean().item()
                        if offload:
                            stats["adam_offloaded_gib"] = round(offloaded_bytes / 2**30, 3)
                            stats["allocated_after_offload_gib"] = round(torch.cuda.memory_allocated(device) / 2**30, 3)
                        if window is not None:
                            window.record(stats, answer_tokens, flow_examples)
                            events.log_step(writer, stats)
                        if not progress.disable:
                            progress.set_postfix_str(_training_postfix(stats, progress.ncols), refresh=False)
                        if progress.disable or not sys.stdout.isatty():
                            print(json.dumps(stats), flush=True)
                        with (output_dir / "steps.jsonl").open("a", encoding="utf-8") as log:
                            print(json.dumps(stats), file=log)
                    progress.update()
                    if global_step >= total_steps:
                        break

            if benchmark:
                if global_step < total_steps:
                    continue
                report = dict(benchmark.summary(), **_memory_stats(device), trainable_parameters=trainable,
                              training=asdict(config), torch_version=torch.__version__, device=str(device))
                report["estimated_train_hours_per_epoch"] = round(
                    len(train_dataset) / report["examples_per_second"] / 3600, 3,
                )
                if device.type == "cuda":
                    report["gpu"] = torch.cuda.get_device_name(device)
                (output_dir / "profile.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                print(json.dumps(report), flush=True)
                return []
            optimizer.zero_grad(set_to_none=True)
            validation_started = monotonic()
            validation_loss = evaluate_sft(model, validation_loader, device, precision) if validation_loader is not None else None
            record = {
                "epoch": epoch, "global_step": global_step,
                "train_sft_loss": sft_sum.item() / answer_tokens,
                "train_flow_loss": flow_sum.item() / flow_examples if flow_examples else None,
                "validation_sft_loss": validation_loss,
            }
            score = -(validation_loss if validation_loss is not None else record["train_sft_loss"])
            if config.selection_metric == "ndcg@10":
                score = evaluate_ndcg10(model, validation_loader, device, tokenizer, config.num_beams,
                                        getattr(flow_batch_builder, "catalog_trie", None), metrics=record)
                record["validation_constrained_ndcg@10"] = score
            record["validation_seconds"] = round(monotonic() - validation_started, 3)
            record.update(_memory_stats(device))
            history.append(record)
            print(json.dumps(record), flush=True)
            if writer is not None:
                events.log_epoch(writer, record)
            checkpoint = (model, tokenizer, optimizer, scheduler, config, epoch, global_step, generator, scaler)
            if not config.save_best_only:
                _save_checkpoint(output_dir / "last", *checkpoint)
            if score > best_score:
                best_score = score
                _save_checkpoint(output_dir / "best", *checkpoint)
            (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
            if global_step >= total_steps:
                break
    if benchmark:
        raise RuntimeError("Not enough completed updates for the benchmark. Check for skipped FP16 steps.")
    return history
