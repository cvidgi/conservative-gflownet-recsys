"""Write scalar events for one experiment, using optimizer updates as the x-axis."""

import json
from contextlib import nullcontext
from pathlib import Path
from time import monotonic


def open_writer(directory):
    if directory is None:
        return nullcontext(None)
    from torch.utils.tensorboard import SummaryWriter

    print(f"TensorBoard events: {directory}", flush=True)
    return SummaryWriter(log_dir=str(directory), flush_secs=5)


def checkpoint_step(checkpoint):
    metadata = Path(checkpoint) / "training_config.json"
    if not metadata.is_file():
        return 0
    return json.loads(metadata.read_text(encoding="utf-8")).get("global_step", 0)


class TrainingWindow:
    """Derive interval means from the epoch sums already synchronized for JSON logging."""

    def __init__(self):
        self.started = monotonic()
        self.examples = 0
        self.tokens = self.flow_examples = 0
        self.sft_sum = self.flow_sum = 0.0

    def record(self, stats, tokens, flow_examples):
        now = monotonic()
        seconds = now - self.started
        if seconds > 0:
            stats["examples_per_second"] = self.examples / seconds
        sft_sum = stats["sft_loss"] * tokens
        stats["interval_sft_loss"] = (sft_sum - self.sft_sum) / (tokens - self.tokens)
        if flow_examples > self.flow_examples:
            flow_sum = stats["flow_loss"] * flow_examples
            stats["interval_flow_loss"] = (flow_sum - self.flow_sum) / (flow_examples - self.flow_examples)
            self.flow_sum = flow_sum
        self.started, self.examples = now, 0
        self.sft_sum, self.tokens, self.flow_examples = sft_sum, tokens, flow_examples


def log_step(writer, stats):
    step = stats["step"]
    for key in ("sft_loss", "flow_loss", "interval_sft_loss", "interval_flow_loss", "grad_norm", "lr"):
        if stats.get(key) is not None:
            writer.add_scalar(f"train/{key}", stats[key], step)
    for key in ("examples_per_second", "peak_allocated_gib", "peak_reserved_gib"):
        if key in stats:
            writer.add_scalar(f"performance/{key}", stats[key], step)


def log_epoch(writer, record):
    for name, value in record.items():
        if value is not None and name.startswith(("train_", "validation_")):
            tag = name.replace("_", "/", 1) if name.startswith("validation_") else f"epoch/{name}"
            writer.add_scalar(tag, value, record["global_step"])
    writer.flush()


def log_evaluation(writer, summary, split, step):
    """Store the best checkpoint separately from the sequence of epoch validations."""
    prefix = f"best/{split}"
    for mode, value in summary["invalid_rate"].items():
        writer.add_scalar(f"{prefix}/{mode}_invalid_rate", value, step)
    for name, value in summary["means"].items():
        writer.add_scalar(f"{prefix}/{name}", value, step)
    for group in ("warm", f"cold_{split}"):
        for name, value in summary["by_target_group"].get(group, {}).items():
            writer.add_scalar(f"{prefix}/{group}/{name}", value, step)
