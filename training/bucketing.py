"""Randomize optimizer updates while keeping prompt lengths similar within each."""

import numpy as np
import torch
from torch.utils.data import Sampler


def _prompt_lengths(dataset):
    """Estimate only the variable history portion, without encoding the dataset."""
    if hasattr(dataset, "examples") and hasattr(dataset, "item_tokens"):
        # A numbered title adds roughly three tokens for the index, dot and
        # newline. Catalog paths already count one EOS, so add two per item.
        sizes = {item: len(path) + 2 for item, path in dataset.item_tokens.items()}
        lengths = (sum(map(sizes.__getitem__, row["history_item_ids"])) for row in dataset.examples)
    else:
        # Accept already-tokenized datasets, e.g. small offline experiments.
        lengths = (len(dataset[i]["prompt_ids"]) for i in range(len(dataset)))
    return np.fromiter(lengths, dtype=np.int32, count=len(dataset))


class LengthBucketBatchSampler(Sampler):
    """Yield one list of indices per optimizer update, including the final tail.

    Shuffle all rows each epoch, sort by estimated length in bounded windows,
    then shuffle whole updates inside each window to avoid a length curriculum.
    The partial update is reserved before sorting so it remains a random sample.
    """

    def __init__(self, dataset, *, batch_size, window_size=256, generator=None):
        if batch_size < 1 or window_size < batch_size:
            raise ValueError("window_size must fit at least one positive batch_size")
        self.batch_size = batch_size
        self.window_size = (window_size // batch_size) * batch_size
        self.generator = generator
        self.lengths = _prompt_lengths(dataset)

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        order = torch.randperm(len(self.lengths), generator=self.generator).numpy()
        full = len(order) - len(order) % self.batch_size
        for start in range(0, full, self.window_size):
            window = order[start:min(start + self.window_size, full)]
            by_length = np.argsort(self.lengths[window], kind="stable")
            batches = window[by_length].reshape(-1, self.batch_size)
            for idx in torch.randperm(len(batches), generator=self.generator).tolist():
                yield batches[idx].tolist()
        if full < len(order):
            yield order[full:].tolist()
