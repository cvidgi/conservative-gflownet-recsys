"""Sparse trie penalties agree with dense masks, including their gradients."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from decoding import build_trie
from losses import two_level_subtb_loss
from losses.support import SupportBuilder


def _mask(trie, paths, shape):
    mask = torch.zeros(shape, dtype=torch.bool)
    for row, path in enumerate(paths):
        for step in range(len(path)):
            mask[row, step, trie[path[:step]]] = True
    return mask


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("invalid,new", [(1.0, 0.1), (2.1, 0.0), (0.25, 0.25), (0.0, 0.3)])
def test_sparse_matches_dense(dtype, invalid, new):
    paths = [(3, 5, 1), (2, 1)]
    train = build_trie(paths + [(3, 6, 1)])
    catalog = build_trie(paths + [(3, 6, 1), (4, 1), (3, 7, 1), (3, 5, 0, 1)])
    builder = SupportBuilder(train, catalog)
    support = builder(paths, 3, "cpu", same_penalty=(invalid == new))
    logits = torch.randn((2, 3, 8), generator=torch.Generator().manual_seed(7), dtype=dtype)
    logits[1, 2] = torch.nan
    logits.requires_grad_()
    flows = torch.tensor(
        [[0, -0.5, -2, -2], [0, -1, -1, torch.nan]],
        dtype=torch.float64 if dtype == torch.float64 else torch.float32, requires_grad=True,
    )

    def evaluate(**kwargs):
        loss = two_level_subtb_loss(
            logits, torch.tensor([[3, 5, 1], [2, 1, -1]]), flows,
            lengths=torch.tensor([3, 2]), alpha_invalid=invalid, alpha_new=new,
            length_weight=0.8, reduction="none", **kwargs,
        )
        return loss, *torch.autograd.grad(loss.sum(), (logits, flows))

    dense = evaluate(
        train_mask=_mask(train, paths, logits.shape), catalog_mask=_mask(catalog, paths, logits.shape),
    )
    sparse = evaluate(support=support)
    for value, reference in zip(sparse, dense):
        torch.testing.assert_close(value, reference)


def test_sparse_preserves_tiny_invalid_probability_and_gradient():
    # Subtracting the allowed mass from 1 would give exactly zero in FP32.
    paths = [(0,)]
    trie = build_trie(paths)
    support = SupportBuilder(trie, trie)(paths, 1, "cpu")
    logits = torch.tensor([[[0.0, -30.0]]], requires_grad=True)
    loss = two_level_subtb_loss(logits, torch.tensor([[0]]), torch.zeros(1, 2), support=support)
    loss.backward()
    expected = torch.exp(torch.tensor(-30.0))
    torch.testing.assert_close(loss, expected, rtol=1e-6, atol=0)
    torch.testing.assert_close(logits.grad[0, 0], torch.stack((-expected, expected)), rtol=1e-6, atol=0)


def test_support_requires_nested_tries():
    with pytest.raises(ValueError, match="subset"):
        SupportBuilder(build_trie([(2, 1)]), build_trie([(3, 1)]))([(2, 1)], 2, "cpu")


def test_sparse_handles_short_final_batch_and_distinct_coefficients():
    paths = [(2, 1), (3, 1)]
    builder = SupportBuilder(build_trie(paths), build_trie(paths + [(4, 1)]))
    for subset in (paths, paths, paths[:1]):
        rich = builder(subset, 2, "cpu")
        assert rich.new_count == len(subset)
        assert rich.indices.shape == (3, 4 * len(subset))
        collapsed = builder(subset, 2, "cpu", same_penalty=True)
        assert collapsed.new_count == 0
        assert collapsed.indices.shape == (3, 3 * len(subset))
        with pytest.raises(ValueError, match="catalog-only"):
            collapsed.penalty(torch.zeros(len(subset), 2, 5), torch.zeros(len(subset), 2), 1.0, 0.1)
