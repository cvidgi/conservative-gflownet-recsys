"""Offline LoRA updates and reloads on a tiny Qwen backbone."""

import json
from pathlib import Path
import sys

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import LLMRecommender
from models.adapters import apply_lora, load_for_evaluation


def tiny_qwen(layers=1):
    torch.manual_seed(17)
    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=layers,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=32,
        eos_token_id=1, pad_token_id=0,
    ))


def test_full_checkpoint_still_loads(tmp_path):
    original = tiny_qwen().eval()
    original.save_pretrained(tmp_path)
    model = load_for_evaluation(tmp_path, dtype=torch.float32, local_files_only=True)
    ids = torch.tensor([[2, 4, 5]])
    torch.testing.assert_close(original(ids).logits, model(ids)["logits"])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("last_layers,targets", [
    (None, ["q_proj", "v_proj"]), (2, ["q_proj", "v_proj"]), (1, ["all-linear"]),
])
def test_lora_update_and_offline_reload(tmp_path, dtype, last_layers, targets):
    pytest.importorskip("peft")
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    tiny_qwen(layers=3).save_pretrained(base)
    model = LLMRecommender.from_pretrained(
        str(base), beta=0.0, local_files_only=True, dtype=dtype,
    )
    ids = torch.tensor([[3, 4, 5, 6, 1]])
    initial = model.eval()(ids)["logits"].detach()
    apply_lora(model, rank=2, alpha=4, last_layers=last_layers, targets=targets)
    assert model._supports_suffix
    trainable = [p for p in model.parameters() if p.requires_grad]
    n = last_layers or 3
    assert len(trainable) == 2 * n * (7 if targets == ["all-linear"] else 2)
    for name, p in model.named_parameters():
        assert p.requires_grad == ("lora_" in name)
        assert p.dtype == (torch.float32 if p.requires_grad else dtype)
    model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(trainable, lr=0.02)
    grad_flags = []
    hooks = [layer.register_forward_hook(lambda _, args, out: grad_flags.append(out.requires_grad))
             for layer in model.backbone.get_decoder().layers]
    loss = model.train()(ids, labels=torch.tensor([[-100, -100, -100, 6, 1]]), loss_only=True)["loss"]
    for hook in hooks:
        hook.remove()
    assert grad_flags == [False] * (3 - n) + [True] * n
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in trainable)
    optimizer.step()
    assert all(optimizer.state[p]["exp_avg"].dtype == torch.float32 for p in trainable)
    expected = model.eval()(ids)["logits"].detach()
    assert not torch.equal(initial, expected)

    model.backbone.save_pretrained(adapter, save_embedding_layers=False)
    assert (adapter / "adapter_model.safetensors").is_file()
    assert not (adapter / "model.safetensors").exists()
    config = json.loads((adapter / "adapter_config.json").read_text())
    assert Path(config["base_model_name_or_path"]) == base.resolve()
    assert config["layers_to_transform"] == (list(range(3 - n, 3)) if last_layers else None)
    restored = load_for_evaluation(adapter, dtype=dtype, local_files_only=True)
    assert not restored.training and restored._supports_suffix
    torch.testing.assert_close(restored(ids)["logits"], expected)
    assert torch.equal(restored.generate(ids[:, :3], max_new_tokens=2),
                       model.generate(ids[:, :3], max_new_tokens=2))


def test_typo_in_part_of_target_list_is_rejected():
    pytest.importorskip("peft")
    model = LLMRecommender(tiny_qwen())
    with pytest.raises(ValueError, match="typo"):
        apply_lora(model, targets=["q_proj", "typo"])
    for bad in (0, -1, 2, 0.5, True):
        with pytest.raises(ValueError, match="last-layers"):
            apply_lora(model, last_layers=bad)
    with pytest.raises(ValueError, match="lm_head"):
        apply_lora(model, targets=["q_proj", "lm_head"], last_layers=1)
    apply_lora(model, targets=["all-linear"])
    assert any("up_proj.lora_" in k for k, p in model.named_parameters() if p.requires_grad)
    assert not model.backbone.get_output_embeddings().weight.requires_grad
