"""LoRA training and evaluation of local adapter-only checkpoints."""

import math
from pathlib import Path

import torch

from .recommender import LLMRecommender


def apply_lora(model, *, rank=8, alpha=16, dropout=0.0, targets=("q_proj", "v_proj"), last_layers=None):
    """Wrap the loaded backbone in place, keeping the suffix projection capability.

    Apply after moving the base to its training dtype. PEFT upcasts the
    trainable adapters to FP32 even when the frozen base is BF16. Restricting
    adapters to the last N Qwen2 blocks leaves the frozen prefix outside autograd.
    """
    from peft import LoraConfig, TaskType, get_peft_model

    if rank < 1 or not 0 < alpha < math.inf or not 0 <= dropout < 1:
        raise ValueError("LoRA requires positive rank and alpha, and 0 <= dropout < 1")
    targets = [targets] if isinstance(targets, str) else list(targets)
    layer_indices = None
    if last_layers is not None:
        if model.config.model_type != "qwen2":
            raise ValueError("--lora-last-layers requires a Qwen2 decoder")
        layers = model.backbone.get_decoder().layers
        if type(last_layers) is not int or not 1 <= last_layers <= len(layers):
            raise ValueError(f"--lora-last-layers must be an integer from 1 to {len(layers)}")
        layer_indices = list(range(len(layers) - last_layers, len(layers)))
        # PEFT cannot combine the string "all-linear" with layer indices.
        # Resolve the projections inside a Qwen2 block, excluding the LM head.
        names = {name.rsplit(".", 1)[-1] for name, module in layers[-1].named_modules()
                 if isinstance(module, torch.nn.Linear)}
        if targets == ["all-linear"]:
            targets = sorted(names)
    else:
        names = {name.rsplit(".", 1)[-1] for name, _ in model.backbone.named_modules()}
    if targets != ["all-linear"]:
        unknown = set(targets) - names
        if not targets or unknown:
            raise ValueError(f"Expected LoRA module names on the backbone, got {targets}")
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=rank, lora_alpha=alpha, lora_dropout=dropout,
        target_modules="all-linear" if targets == ["all-linear"] else targets,
        bias="none", layers_to_transform=layer_indices,
        layers_pattern="layers" if layer_indices is not None else None,
    )
    model.backbone = get_peft_model(
        model.backbone, config, autocast_adapter_dtype=True,
        revision=getattr(model.config, "_commit_hash", None),
    )
    # A relative path to a local base may stop working when evaluation
    # runs from a different directory. Hub IDs stay unchanged.
    base = config.base_model_name_or_path
    if base and Path(base).is_dir():
        config.base_model_name_or_path = str(Path(base).resolve())


def load_for_evaluation(checkpoint, *, dtype, local_files_only=False):
    """Load a full LM or restore a LoRA checkpoint with its original frozen base."""
    if not (Path(checkpoint) / "adapter_config.json").is_file():
        return LLMRecommender.from_pretrained(
            checkpoint, dtype=dtype, local_files_only=local_files_only,
        ).eval()

    from peft import PeftConfig, PeftModel

    config = PeftConfig.from_pretrained(str(checkpoint), local_files_only=True)
    if not config.base_model_name_or_path:
        raise ValueError("Adapter checkpoint does not identify its base model")
    model = LLMRecommender.from_pretrained(
        config.base_model_name_or_path, revision=config.revision,
        dtype=dtype, local_files_only=local_files_only,
    )
    adapter = PeftModel.from_pretrained(
        model.backbone, str(checkpoint), config=config, local_files_only=True,
        is_trainable=False, torch_device="cpu",
    )
    # In BF16 a merged base can round away small updates and change the
    # ranking relative to the unmerged model used for checkpoint selection.
    model.backbone = adapter.merge_and_unload() if dtype == torch.float32 else adapter
    return model.eval()
