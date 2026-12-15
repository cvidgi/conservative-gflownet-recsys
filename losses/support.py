"""Sparse conservative penalties for paths sampled from the train trie."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor


@dataclass(frozen=True)
class SparseSupport:
    """Coordinates [3, N] of allowed (batch, step, token) triples.

    The first entries are train edges, the last new_count are catalog-only
    edges. For equal coefficients we can omit all catalog-only entries.
    """

    indices: Tensor
    new_count: int
    same_penalty: bool

    def penalty(self, log_probs, log_flows, alpha_invalid, alpha_new, *, offsets=None):
        """Sum weighted edge flows without subtracting nearly equal masses."""
        if self.same_penalty and alpha_invalid != alpha_new:
            raise ValueError("This support omits the catalog-only edges")
        coords = self.indices.unbind()
        if offsets is not None:
            rows, steps, tokens = coords
            coords = (offsets[rows] + steps, tokens)
        if not alpha_invalid:
            # Only the sparse catalog-only edges contribute in this case.
            new = tuple(idx[self.indices.size(1) - self.new_count:] for idx in coords)
            values = log_probs[new] + log_flows[new[:-1]] + math.log(alpha_new)
            return torch.zeros_like(log_flows).index_put_(new[:-1], values.exp(), accumulate=True)

        # Start with the invalid coefficient everywhere. Adjust only the
        # allowed edges in log space before exponentiation. The coordinates
        # are unique, so each correction is applied exactly once.
        log_alpha = math.log(alpha_invalid)
        weighted = log_probs + (log_flows + log_alpha).unsqueeze(-1)
        correction = weighted.new_full((self.indices.size(1),), -torch.inf)
        if self.new_count and alpha_new:
            correction[-self.new_count:].fill_(math.log(alpha_new) - log_alpha)
        weighted.index_put_(coords, correction, accumulate=True)
        return weighted.exp_().sum(dim=-1)


class SupportBuilder:
    """Collect sparse support only at states visited by the sampled paths."""

    def __init__(self, train_trie, catalog_trie):
        self.train_trie = train_trie
        self.catalog_trie = catalog_trie
        self._roots = {}

    def _edges(self, prefix, same_penalty):
        train = self.train_trie[prefix]
        if same_penalty or train == self.catalog_trie[prefix]:
            return train, ()
        catalog = self.catalog_trie[prefix]
        new = set(catalog).difference(train)
        if len(train) + len(new) != len(catalog):
            raise ValueError("Train edges must be a subset of catalog edges")
        return train, new

    def _root(self, batch_size, device, same_penalty):
        # The root can have thousands of outgoing tokens. Transfer its
        # coordinates once, including for a short final batch.
        key = (batch_size, device, same_penalty)
        if key not in self._roots:
            def coordinates(ids):
                tokens = torch.tensor(list(ids), dtype=torch.long, device=device)
                rows = torch.arange(batch_size, device=device).repeat_interleave(len(ids))
                return torch.stack((rows, torch.zeros_like(rows), tokens.repeat(batch_size)))

            train, new = self._edges((), same_penalty)
            self._roots[key] = coordinates(train), coordinates(new)
        return self._roots[key]

    def __call__(self, paths, steps, device, *, same_penalty=False):
        train_root, new_root = self._root(len(paths), device, same_penalty)
        train_tail, new_tail = ([], [], []), ([], [], [])
        for row, path in enumerate(paths):
            if not 1 <= len(path) <= steps:
                raise ValueError("Path lengths must be in 1..steps")
            for step in range(1, len(path)):
                train, new = self._edges(path[:step], same_penalty)
                for coords, ids in ((train_tail, train), (new_tail, new)):
                    if ids:
                        coords[0].extend([row] * len(ids))
                        coords[1].extend([step] * len(ids))
                        coords[2].extend(ids)
        # One host-to-device transfer for all non-root edges in the batch.
        split = len(train_tail[0])
        tail = torch.tensor([a + b for a, b in zip(train_tail, new_tail)], dtype=torch.long, device=device)
        indices = torch.cat((train_root, tail[:, :split], new_root, tail[:, split:]), dim=1)
        return SparseSupport(indices, new_root.size(1) + len(new_tail[0]), same_penalty)
