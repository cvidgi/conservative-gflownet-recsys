from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import GenerationConfig, Qwen2Config, Qwen2ForCausalLM

from decoding import beam_recommend, build_trie, parse_item, score_catalog
from decoding.catalog import CatalogConstraint
from metrics import rank_metrics, user_bootstrap
from models import LLMRecommender

PAD, EOS = 0, 1
PATHS = [(2, 3, EOS), (2, 4, EOS), (5, EOS), (2, 3, 6, EOS)]
PROMPTS = [[7, 8, 9, 10], [11, 12, 13]]


def tiny_model():
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=16, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        eos_token_id=EOS, pad_token_id=PAD,
    )
    backbone = Qwen2ForCausalLM(config).eval()
    backbone.generation_config = GenerationConfig(eos_token_id=EOS, pad_token_id=PAD)
    return LLMRecommender(backbone)


def test_trie_and_parse():
    trie = build_trie(PATHS)
    assert trie[()] == [2, 5]
    assert trie[(2,)] == [3, 4]
    assert trie[(2, 3)] == [EOS, 6]
    assert (2, 3, EOS) not in trie
    items = {path: index for index, path in enumerate(PATHS)}
    assert parse_item([2, 3, EOS, PAD], EOS, items) == 0
    assert parse_item([2, 3, 6], EOS, items) is None
    assert parse_item([7, EOS], EOS, items) is None


def test_batched_catalog_constraint_preserves_beam_scores():
    from transformers import PrefixConstrainedLogitsProcessor

    trie = build_trie(PATHS)
    batched = CatalogConstraint(trie, 2, EOS)
    original = PrefixConstrainedLogitsProcessor(lambda _, ids: trie.get(tuple(ids[2:].tolist()), [EOS]), 2)
    seqs = torch.tensor([[7, 8, 2, 3], [7, 8, 5, EOS], [7, 9, 2, 4], [7, 9, 2, 3]])
    for width in (2, 3, 4):
        scores = torch.randn(4, 16).log_softmax(-1)
        ids = seqs[:, :width]
        torch.testing.assert_close(batched(ids, scores), original(ids, scores), rtol=0, atol=0)


def test_metrics():
    assert rank_metrics(3, [1, 5]) == {"ndcg@1": 0.0, "ndcg@5": 0.5, "hr@1": 0.0, "hr@5": 1.0}
    assert rank_metrics(None, [5]) == {"ndcg@5": 0.0, "hr@5": 0.0}
    assert user_bootstrap([1.0, 1.0, 1.0], [1, 1, 2]) == (1.0, 1.0, 1.0)


@torch.no_grad()
def test_catalog_scores():
    model = tiny_model()
    for prompt in PROMPTS:
        scores = score_catalog(model.backbone, prompt, PATHS, chunk_size=3)
        for path, score in zip(PATHS, scores):
            logits = model.backbone(input_ids=torch.tensor([prompt + list(path)])).logits[0]
            log_probs = logits[len(prompt) - 1:-1].float().log_softmax(-1)
            expected = log_probs.gather(-1, torch.tensor(path).unsqueeze(-1)).sum()
            assert torch.allclose(score, expected, atol=1e-4), (score, expected)


def test_exhaustive_constrained_beam_matches_catalog_ranking():
    model = tiny_model()
    width = max(map(len, PROMPTS))
    ids = torch.tensor([[PAD] * (width - len(prompt)) + prompt for prompt in PROMPTS])
    mask = torch.tensor([[0] * (width - len(prompt)) + [1] * len(prompt) for prompt in PROMPTS])
    item_by_path = {path: index for index, path in enumerate(PATHS)}
    lists = beam_recommend(
        model, ids, mask, item_by_path, k=len(PATHS), num_beams=len(PATHS),
        max_new_tokens=max(map(len, PATHS)), eos_token_id=EOS, pad_token_id=PAD,
        trie=build_trie(PATHS),
    )
    for prompt, items in zip(PROMPTS, lists):
        scores = score_catalog(model.backbone, prompt, PATHS, chunk_size=3)
        assert items == scores.argsort(descending=True).tolist(), (items, scores)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"{name}: ok")
