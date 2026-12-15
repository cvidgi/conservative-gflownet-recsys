import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import GenerationConfig, Qwen2Config, Qwen2ForCausalLM

from decoding import beam_recommend, build_trie, parse_item, score_catalog
from decoding.catalog import CatalogConstraint, catalog_rank_at_k
from metrics import rank_metrics, user_bootstrap
from models import LLMRecommender
from scripts.compare_h1_h2 import compare
from scripts.run_h1_h2 import parse_args, stages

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


def test_catalog_cutoffs_match_full_ranking_even_when_beams_miss():
    model = tiny_model()
    prompt = PROMPTS[0]
    scores = score_catalog(model.backbone, prompt, PATHS, chunk_size=3)
    best = PATHS[scores.argmax()]
    for path, score in zip(PATHS, scores):
        rank = int((scores > score).sum()) + 1
        for candidates in ([best, best, path], PATHS):
            actual = catalog_rank_at_k(model.backbone, prompt, PATHS, path, candidates, k=2, chunk_size=2)
            assert actual == (rank if rank <= 2 else None)


def test_full_video_games_plan():
    args = parse_args([])
    assert args.seeds == [42]
    assert parse_args(["--seeds", "42", "43", "44"]).seeds == [42, 43, 44]
    train, evaluate, conservative, other_eval = [cmd for cmd, _ in stages(args, args.seeds[0])]
    for cmd, variant in ((train, "flower"), (conservative, "cflower")):
        assert cmd[cmd.index("--variant") + 1] == variant
        assert "--max-steps" not in cmd and "--max-train-examples" not in cmd
        assert "--lora" in cmd and "Qwen/Qwen2.5-0.5B-Instruct" in cmd
    for cmd in (evaluate, other_eval):
        assert cmd[cmd.index("--catalog-users") + 1] == -1
        assert "--max-examples" not in cmd and "--reserve-item-tokens" in cmd
        assert cmd[cmd.index("--split") + 1] == "test"


def test_paired_seed_report():
    def write(name, free, constrained):
        path = tmp_path / name
        path.mkdir()
        (path / "summary.json").write_text(json.dumps({"invalid_rate": {"free": 0.1, "constrained": 0}}))
        (path / "examples.csv").write_text(
            "example_index,user_id,target_item_id,free_ndcg@10,constrained_ndcg@10,catalog_ndcg@10\n"
            f"0,1,7,{free},{constrained},0\n1,1,9,{free},{constrained},0\n2,2,8,{free},{constrained},0\n"
        )
        return path

    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        plain = [write(f"s{i}", 0, 0) for i in range(3)]
        penalized = [write(f"c{i}", 1, value) for i, value in enumerate([0.5, 0.25, 0.75])]
        report = compare(plain, penalized, [42, 43, 44], samples=20)
        pilot = compare(plain[:1], penalized[:1], [42], samples=20)
    assert report["users"] == 2 and report["examples"] == 3
    assert report["scores"]["csubtb"]["constrained_ndcg@10"] == {"mean": 0.5, "std": 0.25}
    result = report["metrics"]["ndcg@10"]
    assert result["D"]["low"] == 0.5 and result["delta_catalog"]["mean"] == 0
    assert result["h1_supported"] and result["h2_supported"]
    assert pilot["metrics"]["ndcg@10"]["h2_supported"] is None


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"{name}: ok")
