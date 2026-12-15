"""Optimizer groups keep all examples and reduce unnecessary prompt padding."""

from pathlib import Path
import sys

import pytest
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets.language_model import RecommendationCollator, UpdateCollator
from training.bucketing import LengthBucketBatchSampler


def samples(count):
    examples = []
    for i in range(count):
        prompt = [i + 1] * (1 + i % 64)
        examples.append(dict(prompt_ids=prompt, input_ids=prompt + [2], labels=[-100] * len(prompt) + [2]))
    return examples


@pytest.mark.parametrize("count", [0, 3, 16, 23, 64, 69, 1031])
def test_random_tail_and_coverage(count):
    sampler = LengthBucketBatchSampler(samples(count), batch_size=16, window_size=66,
                                       generator=torch.Generator().manual_seed(7))
    groups = list(sampler)
    assert len(groups) == len(sampler) == (count + 15) // 16
    assert sorted(i for group in groups for i in group) == list(range(count))
    assert all(len(group) == 16 for group in groups[:-1])
    remainder = count % 16
    if remainder:
        order = torch.randperm(count, generator=torch.Generator().manual_seed(7)).tolist()
        assert groups[-1] == order[-remainder:]


def test_epoch_shuffling_reproducibility_and_padding():
    dataset = samples(2048)

    def sampler(seed):
        return LengthBucketBatchSampler(dataset, batch_size=16, window_size=256,
                                        generator=torch.Generator().manual_seed(seed))

    first, replay = sampler(42), sampler(42)
    epoch1, epoch2 = list(first), list(first)
    assert epoch1 == list(replay)
    assert epoch2 == list(replay)
    assert epoch1 != epoch2 and epoch1 != list(sampler(43))
    widths = [max(first.lengths[group]) for group in epoch1]
    assert widths[:16] != sorted(widths[:16])
    random = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(42)).numpy()
    unbucketed = first.lengths[random].reshape(-1, 16).max(axis=1)
    assert sum(widths) < 0.75 * sum(unbucketed)


def test_catalog_estimate_avoids_retokenization():
    class Dataset:
        examples = [{"history_item_ids": [10, 10]}, {"history_item_ids": [20]}]
        item_tokens = {10: (111, 1), 20: (222, 333, 1)}

        def __len__(self):
            return len(self.examples)

        def __getitem__(self, index):
            raise AssertionError("Unexpected tokenization")

    sampler = LengthBucketBatchSampler(Dataset(), batch_size=1)
    assert sampler.lengths.tolist() == [8, 5]


def test_update_collation_and_invalid_window():
    class Tokenizer:
        pad_token_id = 0

    dataset = samples(37)
    with pytest.raises(ValueError, match="window_size"):
        LengthBucketBatchSampler(dataset, batch_size=16, window_size=8)
    sampler = LengthBucketBatchSampler(dataset, batch_size=16, window_size=32)
    loader = DataLoader(dataset, batch_sampler=sampler,
                        collate_fn=UpdateCollator(RecommendationCollator(Tokenizer()), 8))
    updates = list(loader)
    assert [[len(b["input_ids"]) for b in group] for group in updates] == [[8, 8], [8, 8], [5]]
    ids = [idx for group in updates for b in group for idx in b["input_ids"][:, 0].tolist()]
    assert sorted(ids) == list(range(1, len(dataset) + 1))
