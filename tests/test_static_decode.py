"""Test the cached decoder against full, unpadded Qwen2 forwards."""

import sys
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import LLMRecommender
from models.adapters import apply_lora
from training.flow_batch import FlowBatchBuilder
from training.static_decode import StaticDecoder


def small_model():
    torch.manual_seed(7)
    config = Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
                         eos_token_id=1, pad_token_id=0)
    return LLMRecommender(Qwen2ForCausalLM(config))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA graph capture"))])
@torch.no_grad()
def test_cache_reused_with_different_widths_and_updated_adapters(device):
    pytest.importorskip("peft")
    model = small_model().to(device)
    apply_lora(model, last_layers=1)
    model.eval()
    decoder = model.backbone.get_decoder()
    cache = None
    for prompts in ([[0, 0, 5, 6], [7, 8, 9, 10]], [[7, 6], [0, 8]], [[1, 3, 5], [0, 4, 6]]):
        ids = torch.tensor(prompts, device=device)
        if cache is None:
            cache = StaticDecoder(decoder, ids, 16, cuda_graphs=device == "cuda")
        # A captured graph must read current adapter weights on every replay.
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(0, 0.1)
        hidden = cache.prefill(ids, ids.ne(0).long())
        for step in range(4):
            for row, tokens in enumerate(ids):
                real = tokens[tokens != 0].unsqueeze(0)
                expected = decoder(input_ids=real, use_cache=False).last_hidden_state[0, -1]
                torch.testing.assert_close(hidden[row], expected, atol=2e-5, rtol=2e-4)
            tokens = torch.tensor([11+step, 16+step], device=device)
            ids = torch.cat((ids, tokens[:, None]), dim=1)
            hidden = cache.step(tokens)
    if device == "cuda":
        assert cache.graph is not None and cache.checks_remaining == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sampled_complete_titles_and_short_final_batch(dtype):
    class Tokenizer:
        eos_token_id, pad_token_id = 1, 0

    model = small_model().to(dtype).train()
    paths = {1: (2, 1), 2: (2, 3, 4, 5, 6, 1), 3: (2, 3, 4, 5, 7, 1),
             4: (3, 5, 1), 5: (4, 5, 6, 1)}
    builder = FlowBatchBuilder(Tokenizer(), paths, {1: 5, 2: 2, 3: 1, 4: 2, 5: 0},
                               fast_sampler=True, device_trie=True, max_length=24)
    for n in (3, 1, 3):
        prompts = torch.tensor([[0, 7, 8], [9, 8, 6], [0, 0, 8]])[:n]
        sampled = builder._sample_paths(model, prompts, prompts.ne(0).long())
        assert len(sampled) == n and all(path in builder.log_flows and path[-1] == 1 for path in sampled)
        assert paths[5] not in sampled and model.training
        assert builder._device_sampler.decode.batch == 3


@torch.no_grad()
def test_replay_guard_rejects_stale_output_on_second_update():
    # Exercise the guard on CPU as well as the actual CUDA test above.
    decoder = small_model().eval().backbone.get_decoder()
    ids = torch.tensor([[2, 3]])
    cache = StaticDecoder(decoder, ids, 12, cuda_graphs=True)

    class StaleReplay:
        def replay(self):
            if not hasattr(cache, "hidden"):
                cache.hidden = cache._forward()

    cache.graph = StaleReplay()
    cache.prefill(ids, torch.ones_like(ids))
    cache.step(torch.tensor([4]))
    cache.prefill(ids, torch.ones_like(ids))
    with pytest.raises(AssertionError, match="CUDA graph decoder mismatch"):
        cache.step(torch.tensor([5]))
