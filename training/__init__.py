"""Training and validation shared by the LLM recommenders."""

from .trainer import TrainConfig, evaluate_sft, resolve_device, train_model

__all__ = ["TrainConfig", "evaluate_sft", "resolve_device", "train_model"]
