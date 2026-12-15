"""The checkpoint score and all validation slices use the same beam search."""

import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets.language_model import RecommendationCollator, RecommendationDataset
from training.trainer import evaluate_ndcg10


@pytest.mark.parametrize("groups", [
    {1: "warm", 2: "cold_validation", 3: "cold_test"},
    {1: "warm", 2: "filtered_warm", 3: "cold_test"},
    None,
])
def test_validation_reports_only_present_groups(tmp_path, monkeypatch, groups):
    examples = tmp_path / "validation.jsonl"
    examples.write_text("".join(json.dumps({"target_item_id": i, "history_item_ids": []}) + "\n"
                                for i in [1, 2, 1, 3]))
    tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [7], eos_token_id=1, pad_token_id=0)
    catalog = pd.DataFrame({"item_id": [1, 2, 3], "title": ["A", "B", "C"]})
    dataset = RecommendationDataset(examples, catalog, tokenizer, item_groups=groups,
                                    item_tokens={1: (3, 1), 2: (4, 1), 3: (5, 1)})
    loader = DataLoader(dataset, batch_size=3, collate_fn=RecommendationCollator(tokenizer))
    model = torch.nn.Module()
    model.backbone = SimpleNamespace(generation_config=None)
    recommend = Mock(side_effect=[[[1], [1, 2], [3]], [[3]]])
    monkeypatch.setattr("training.trainer.beam_recommend", recommend)
    metrics = {}
    score = evaluate_ndcg10(model, loader, "cpu", tokenizer, 10, metrics=metrics)

    rank_two = 1 / math.log2(3)
    assert score == pytest.approx((2 + rank_two) / 4)
    assert recommend.call_count == len(loader)
    assert model.training and model.backbone.generation_config is None
    expected = {"validation_constrained_hr@10": 0.75}
    if groups:
        expected.update({"validation_warm_constrained_ndcg@10": 0.5, "validation_warm_constrained_hr@10": 0.5})
        if groups[2] == "cold_validation":
            expected.update({"validation_cold_constrained_ndcg@10": rank_two,
                             "validation_cold_constrained_hr@10": 1.0})
    assert metrics == pytest.approx(expected)
