"""Verify exact on-device sampling and deterministic suffix recovery."""

import math
from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from decoding import build_trie
from training import device_trie
from training.device_trie import DeviceTrie


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("width", [2, 256])
@pytest.mark.parametrize("pass_depth", [True, False])
def test_logits_and_paths_match_trie(monkeypatch, device, width, pass_depth):
    # Include two wide branches with shared overflow tokens, a terminal
    # branch at the root, and a forced token before a later decision.
    paths = [(2, 7, 1), (2, 8, 1), (2, 9, 1), (2, 10, 4, 1),
             (3, 5, 1), (3, 6, 1), (3, 9, 1), (3, 11, 1), (4, 1),
             (5, 6, 1), (5, 6, 7, 1), (5, 6, 10, 8, 1)]
    monkeypatch.setattr(DeviceTrie, "_LOCAL_WIDTH", width)
    trie = build_trie(paths)
    sampler = DeviceTrie(trie, 1, device)
    assert sampler.max_depth == 3
    nodes = torch.full((len(paths),), sampler.initial, device=device)
    torch.manual_seed(7)
    weight = torch.randn(16, 8, device=device)
    hidden = torch.randn(len(paths), 8, device=device)
    full = F.linear(hidden, weight)

    def choose(scores):
        # Inspect the actual logits entering the categorical draw, before
        # forcing each row to follow a different known path.
        selected = []
        for i, path in enumerate(paths):
            if nodes[i] < 0:
                options = [1]
                selected.append(0)
            else:
                options = trie[path[:depth]]
                selected.append(options.index(path[depth]))
            torch.testing.assert_close(scores[i, :len(options)], full[i, options])
            assert torch.isneginf(scores[i, len(options):]).all()
        return torch.tensor(selected, dtype=torch.long, device=device)

    monkeypatch.setattr(device_trie, "_draw", choose)
    for depth in range(sampler.max_depth):
        kwargs = {"depth": depth} if pass_depth else {}
        tokens, following = sampler.sample(hidden, weight, nodes, root=depth == 0, **kwargs)
        assert tokens.tolist() == [1 if node < 0 else path[depth] for node, path in zip(nodes.tolist(), paths)]
        torch.testing.assert_close(following[nodes < 0], nodes[nodes < 0])
        nodes = following
        if depth == 0:
            assert nodes[8] < 0 and nodes[9] > 0
            with pytest.raises(ValueError, match="unresolved"):
                sampler.to_paths(nodes)
    assert sampler.to_paths(nodes) == paths


def test_one_title_and_finished_rows():
    path = (2, 5, 4, 1)
    sampler = DeviceTrie(build_trie([path]), 1, "cpu")
    assert sampler.max_depth == 1
    weight = torch.randn(6, 8)
    hidden = torch.randn(2, 8)
    tokens, nodes = sampler.sample(hidden, weight, torch.zeros(2, dtype=torch.long), root=True)
    assert tokens.tolist() == [2, 2]
    assert sampler.to_paths(nodes) == [path, path]
    tokens, following = sampler.sample(hidden, weight, nodes)
    assert tokens.tolist() == [1, 1]
    torch.testing.assert_close(following, nodes)


def test_draws_follow_conditional_probabilities():
    torch.manual_seed(12)
    sampler = DeviceTrie(build_trie([(2, 1), (2, 3, 1)]), 1, "cpu")
    n = 4096
    hidden = torch.ones(n, 1)
    weight = torch.tensor([[100.0], [0.0], [100.0], [math.log(3.0)]])
    _, nodes = sampler.sample(hidden, weight, torch.zeros(n, dtype=torch.long), root=True)
    tokens, nodes = sampler.sample(hidden, weight, nodes, depth=1)
    assert abs((tokens == 3).float().mean().item() - 0.75) < 0.04
    assert all(path in {(2, 1), (2, 3, 1)} for path in sampler.to_paths(nodes))
