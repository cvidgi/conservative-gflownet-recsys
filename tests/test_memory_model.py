"""Verify suffix projection against full causal logits on a tiny offline Qwen."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from models import FlowBatch, LLMRecommender


def _model(backbone=Qwen2ForCausalLM):
    torch.manual_seed(7)
    config = Qwen2Config(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=32,
        eos_token_id=1, pad_token_id=0,
    )
    return LLMRecommender(backbone(config))


@pytest.mark.parametrize("size,checkpointing", [(1, True), (2, False), (2, True)])
def test_loss_only_matches_full_logits_and_gradients(size, checkpointing):
    model = _model().train()
    if checkpointing:
        model.backbone.gradient_checkpointing_enable()
    ids = torch.tensor([[8, 9, 10, 11, 4, 1], [7, 8, 3, 5, 1, 0]])[:size]
    labels = torch.tensor([[-100, -100, -100, -100, 4, 1], [-100, -100, 3, 5, 1, -100]])[:size]
    sampled = torch.tensor([[8, 9, 10, 11, 6, 3, 1], [7, 8, 5, 1, 0, 0, 0]])[:size]
    train_mask = torch.zeros(size, 3, 16, dtype=torch.bool)
    train_mask[:, :, 1:7] = True
    flow = FlowBatch(
        input_ids=sampled, attention_mask=sampled.ne(0).long(), response_starts=torch.tensor([4, 2])[:size],
        log_flows=torch.tensor([[0., -1., -2., -2.], [0., -1., -1., 0.]])[:size],
        lengths=torch.tensor([3, 2])[:size], train_mask=train_mask,
        catalog_mask=train_mask | (torch.arange(16) == 7),
    )
    widths = []
    model.backbone.lm_head.register_forward_pre_hook(lambda module, args: widths.append(args[0].size(1)))
    args = (ids, ids.ne(0).long(), labels, flow)
    full = model(*args)
    full["loss"].backward()
    grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    widths.clear()
    reduced = model(*args, loss_only=True)
    assert widths == ([2, 3] if size == 1 else [4, 5])
    assert reduced["logits"] is None
    for key in ("sft_loss", "flow_loss", "loss"):
        torch.testing.assert_close(reduced[key], full[key])
    reduced["loss"].backward()
    for param, expected in zip(model.parameters(), grads):
        torch.testing.assert_close(param.grad, expected, atol=1e-5, rtol=1e-4)

    with torch.no_grad():
        validation = model.eval()(*args[:3], loss_only=True)
    torch.testing.assert_close(validation["sft_loss"], full["sft_loss"])
    assert validation["flow_loss"] is None


def test_loss_only_falls_back_when_backbone_lacks_suffix_support():
    class FullOnlyQwen(Qwen2ForCausalLM):
        def forward(self, **kwargs):
            assert "logits_to_keep" not in kwargs
            return super().forward(**kwargs)

    model = _model(FullOnlyQwen).eval()
    ids = torch.tensor([[7, 8, 4, 1]])
    labels = torch.tensor([[-100, -100, 4, 1]])
    loss = model(ids, labels=labels, loss_only=True)["loss"]
    torch.testing.assert_close(loss, model.backbone(input_ids=ids, labels=labels).loss)


def test_shared_bfloat16_trajectory_uses_float32_losses():
    model = _model().bfloat16().train()
    model.backbone.gradient_checkpointing_enable()
    ids = torch.tensor([[8, 9, 10, 4, 1]])
    mask = torch.ones_like(ids)
    labels = torch.tensor([[-100, -100, -100, 4, 1]])
    support = torch.ones(1, 2, 16, dtype=torch.bool)
    flow = FlowBatch(ids, mask, torch.tensor([3]), torch.tensor([[0., -1., -2.]]),
                     train_mask=support, catalog_mask=support)
    result = model(ids, mask, labels, flow, loss_only=True)
    assert result["sft_loss"].dtype == result["flow_loss"].dtype == torch.float32
    result["loss"].backward()
    assert all(p.grad.dtype == torch.bfloat16 and p.grad.isfinite().all() for p in model.parameters())
