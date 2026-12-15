"""Check train-trie sampling against unmasked Qwen logits at every branch."""

import sys
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from decoding import build_trie
from models import LLMRecommender
from training.sampler import sample_trie_paths


def _model():
    torch.manual_seed(7)
    config = Qwen2Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=32,
        eos_token_id=1, pad_token_id=0, attention_dropout=0.2,
    )
    return LLMRecommender(Qwen2ForCausalLM(config))


@pytest.mark.parametrize("lora", [False, True])
def test_cached_decisions_match_full_logits(monkeypatch, lora):
    model = _model()
    if lora:
        peft = pytest.importorskip("peft")
        model.backbone = peft.get_peft_model(model.backbone, peft.LoraConfig(
            r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
            init_lora_weights=False, lora_dropout=0.2,
        ))
    ids = torch.tensor([[0, 0, 16], [0, 17, 18], [19, 20, 21]])
    paths = [(4, 5, 6, 7, 8, 1), (10, 11, 12, 1), (4, 1)]
    trie = build_trie(paths + [(4, 5, 6, 7, 9, 1), (10, 11, 13, 1), (10, 14, 1)])
    # Force different decisions on rows with different prompt lengths.
    # Include an EOS-vs-continuation decision and a two-token forced chain.
    decisions = []
    model.eval()
    with torch.no_grad():
        for depth, rows in [(0, [0, 1, 2]), (1, [0, 1, 2]), (2, [1]), (4, [0])]:
            options = [trie[paths[row][:depth]] for row in rows]
            union = list(dict.fromkeys(token for tokens in options for token in tokens))
            expected, actions = [], []
            for row, tokens in zip(rows, options):
                full = ids[row, ids[row] != 0].tolist() + list(paths[row][:depth])
                logits = model.backbone(input_ids=torch.tensor([full])).logits[0, -1]
                masked = torch.full_like(logits, -torch.inf)
                masked[tokens] = logits[tokens]
                expected.append(masked.softmax(dim=-1)[union])
                actions.append([union.index(paths[row][depth])])
            decisions.append((torch.stack(expected), torch.tensor(actions)))

    def choose(probs, num_samples):
        assert num_samples == 1
        expected, actions = decisions.pop(0)
        torch.testing.assert_close(probs, expected)
        return actions

    monkeypatch.setattr(torch, "multinomial", choose)
    model.train()
    model.backbone.gradient_checkpointing_enable()
    widths = []
    model.backbone.get_decoder().register_forward_pre_hook(
        lambda module, args, kwargs: widths.append(kwargs["input_ids"].size(1)), with_kwargs=True,
    )
    assert sample_trie_paths(model, ids, ids.ne(0).long(), trie, 1) == paths
    assert not decisions
    assert widths == [3, 1, 1, 2]
    assert model.training and model.backbone.training


def test_forced_prefix_and_suffix_skip_all_unnecessary_forwards():
    model = _model().eval()
    widths = []
    model.backbone.get_decoder().register_forward_pre_hook(
        lambda module, args, kwargs: widths.append(kwargs["input_ids"].size(1)), with_kwargs=True,
    )
    ids = torch.tensor([[6, 7]])
    paths = [(2, 3, 4, 5, 1), (2, 3, 8, 9, 1)]
    assert sample_trie_paths(model, ids, torch.ones_like(ids), build_trie(paths[:1]), 1) == paths[:1]
    assert widths == []
    assert sample_trie_paths(model, ids, torch.ones_like(ids), build_trie(paths), 1)[0] in paths
    assert widths == [4]
    assert not model.training


def test_unsupported_head_falls_back_and_failure_restores_training_mode():
    model = _model().train()
    ids = torch.tensor([[6, 7]])
    with pytest.raises(KeyError):
        sample_trie_paths(model, ids, torch.ones_like(ids), {}, 1)
    assert model.training
    model.backbone.lm_head = torch.nn.Linear(16, 32, bias=True)
    assert sample_trie_paths(model, ids, torch.ones_like(ids), {}, 1) is None
