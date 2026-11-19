"""A shared PyTorch training loop; Flow batches are supplied by a callback."""

import json
import math
import random
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from typing import Optional

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from datasets.language_model import RecommendationCollator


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


def resolve_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _resolve_precision(device, precision):
    bf16_available = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if precision == "auto":
        return "bfloat16" if bf16_available else "float32"
    if precision not in ("float32", "bfloat16") or (precision == "bfloat16" and not bf16_available):
        raise ValueError("Use float32, or bfloat16 on a supported CUDA device")
    return precision


def _autocast(device, precision):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if precision == "bfloat16" else nullcontext()


def _to_device(batch, device):
    return {name: value.to(device) for name, value in batch.items()}


@torch.no_grad()
def evaluate_sft(model, loader, device, precision="float32"):
    """Token-weighted answer CE, also usable for a Flow model without sampling."""
    previous_mode = model.training
    model.eval()
    loss_sum, token_count = 0.0, 0
    try:
        for batch in loader:
            batch = _to_device(batch, device)
            with _autocast(device, precision):
                logits = model(batch["input_ids"], attention_mask=batch["attention_mask"])["logits"]
                labels = batch["labels"][:, 1:]
                loss = F.cross_entropy(
                    logits[:, :-1].float().transpose(1, 2), labels,
                    ignore_index=-100, reduction="sum",
                )
            loss_sum += loss.item()
            token_count += (labels != -100).sum().item()
    finally:
        model.train(previous_mode)
    if token_count == 0:
        raise ValueError("Validation contains no supervised answer tokens")
    return loss_sum / token_count


def _save_checkpoint(directory, model, tokenizer, optimizer, scheduler, config, epoch, global_step, generator):
    directory.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    metadata = {
        "model_class": type(model).__name__, "training": asdict(config),
        "loss": {name: getattr(model, name) for name in ("beta", "alpha_invalid", "alpha_new", "length_weight")},
    }
    (directory / "training_config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    torch.save({
        "epoch": epoch, "global_step": global_step,
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "loader_rng": generator.get_state(),
    }, directory / "training_state.pt")


def train_model(
    model, tokenizer, train_dataset, validation_dataset=None, *, output_dir,
    config=None, flow_batch_builder=None,
):
    """Train SFT, or SFT + Flow when a trajectory builder is provided.

    flow_batch_builder(model, device_batch) must return a device-aligned
    FlowBatch. It is called only for training with beta > 0. Sampling, rewards
    and masks belong to that builder; no logged answers are substituted for it.

    SFT gradients are weighted by answer-token counts across each accumulation
    group, including a short final group. The optional Flow term averages the
    builder's per-microbatch losses over that group's actual microbatch count.
    Validation/checkpoint selection uses answer CE, not recommendation metrics.
    Checkpoints include optimizer state; automatic resume is not implemented.
    """
    config = config or TrainConfig()
    if (min(config.epochs, config.batch_size, config.gradient_accumulation_steps, config.log_every) < 1
            or len(train_dataset) == 0 or (config.max_steps is not None and config.max_steps < 1)):
        raise ValueError("Use a nonempty training set and positive epoch, batch and step counts")
    if model.beta > 0 and flow_batch_builder is None:
        raise ValueError("Flow training requires flow_batch_builder; use SFT until it is provided")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    device = resolve_device(config.device)
    precision = _resolve_precision(device, config.precision)
    model.to(device=device, dtype=torch.float32)
    if config.gradient_checkpointing:
        model.backbone.gradient_checkpointing_enable()
    collator = RecommendationCollator(tokenizer)
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True,
        collate_fn=collator, num_workers=config.num_workers, generator=generator,
    )
    validation_loader = None
    if validation_dataset is not None:
        validation_loader = DataLoader(
            validation_dataset, batch_size=config.batch_size, shuffle=False,
            collate_fn=collator, num_workers=config.num_workers,
        )
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=config.weight_decay)
    total_steps = config.epochs * math.ceil(len(train_loader) / config.gradient_accumulation_steps)
    if config.max_steps is not None:
        total_steps = min(total_steps, config.max_steps)
    warmup_steps = int(total_steps * config.warmup_ratio)

    def lr_scale(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    history, global_step, best_loss = [], 0, math.inf
    print(f"Training on {device}, precision={precision}, optimizer steps={total_steps}", flush=True)
    for epoch in range(1, config.epochs + 1):
        model.train()
        iterator = iter(train_loader)
        sft_sum, answer_tokens, flow_sum, flow_batches = 0.0, 0, 0.0, 0
        while True:
            group = list(islice(iterator, config.gradient_accumulation_steps))
            if not group:
                break
            group_tokens = sum((batch["labels"][:, 1:] != -100).sum().item() for batch in group)
            optimizer.zero_grad(set_to_none=True)
            for batch in group:
                batch = _to_device(batch, device)
                flow_batch = None
                if model.beta > 0:
                    flow_batch = flow_batch_builder(model, batch)
                    # A sampler may temporarily use eval mode.
                    model.train()
                tokens = (batch["labels"][:, 1:] != -100).sum().item()
                with _autocast(device, precision):
                    output = model(
                        batch["input_ids"], attention_mask=batch["attention_mask"],
                        labels=batch["labels"], flow_batch=flow_batch,
                    )
                    loss = output["sft_loss"] * (tokens / group_tokens)
                    if output["flow_loss"] is not None:
                        loss = loss + model.beta * output["flow_loss"] / len(group)
                loss.backward()
                sft_sum += output["sft_loss"].detach().item() * tokens
                answer_tokens += tokens
                if output["flow_loss"] is not None:
                    flow_sum += output["flow_loss"].detach().item()
                    flow_batches += 1
                del output, loss, batch, flow_batch
            torch.nn.utils.clip_grad_norm_(parameters, config.max_grad_norm)
            optimizer.step()
            scheduler.step()
            global_step += 1
            if global_step % config.log_every == 0:
                print(f"epoch={epoch} step={global_step} sft_loss={sft_sum / answer_tokens:.4f}", flush=True)
            if global_step >= total_steps:
                break

        validation_loss = evaluate_sft(model, validation_loader, device, precision) if validation_loader is not None else None
        record = {
            "epoch": epoch, "global_step": global_step,
            "train_sft_loss": sft_sum / answer_tokens,
            "train_flow_loss": flow_sum / flow_batches if flow_batches else None,
            "validation_sft_loss": validation_loss,
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        _save_checkpoint(output_dir / "last", model, tokenizer, optimizer, scheduler, config, epoch, global_step, generator)
        selection_loss = validation_loss if validation_loss is not None else record["train_sft_loss"]
        if selection_loss < best_loss:
            best_loss = selection_loss
            _save_checkpoint(output_dir / "best", model, tokenizer, optimizer, scheduler, config, epoch, global_step, generator)
        (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        if global_step >= total_steps:
            break
    return history
