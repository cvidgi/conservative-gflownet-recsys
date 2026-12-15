"""Device-resident categorical sampling over the edges of a train trie."""

import torch
from torch.nn import functional as F


def _draw(scores):
    # Gumbel-max gives softmax sampling directly from unnormalized logits.
    # All operations have static output sizes and stay on the input device.
    logits = scores.float()
    noise = torch.empty_like(logits).exponential_().log_()
    return (logits - noise).argmax(dim=-1)


class DeviceTrie:
    """Positive IDs denote unresolved prefixes, negative IDs complete titles.

    The root uses a shared projection. Non-root nodes index contiguous ranges
    of outgoing edges. The large first-token branches in Movies and CDs need
    a wider projection than the remaining levels, so they have a separate
    width bound. All widths are computed once on the host.
    """

    initial = 0
    _LOCAL_WIDTH = 256

    def __init__(self, trie, eos_id, device):
        self.eos_id = eos_id
        self.max_depth = 1
        self._paths = []
        # Node zero doubles as a dummy EOS self-loop after the root call.
        metadata = [(0, 1, 0)]
        tokens, children = [eos_id], [-1]
        overflow_ids, overflow_columns = {}, []
        widths = [1, 1]

        def visit(prefix):
            options = trie.get(prefix)
            if not options:
                raise ValueError("A train trie must have a root and every title must end with EOS")
            targets = []
            for token in options:
                path = prefix + (token,)
                if token == eos_id:
                    self._paths.append(path)
                    targets.append(-len(self._paths))
                else:
                    targets.append(visit(path))
            if not prefix:
                self._root_ids = torch.tensor(options, dtype=torch.long, device=device)
                self._root_children = torch.tensor(targets, dtype=torch.long, device=device)
                return self.initial
            # Collapse only a fully determined suffix. A forced token before
            # a later branch still has to enter the decoder's KV cache.
            if len(options) == 1 and targets[0] < 0:
                return targets[0]
            depth = len(prefix)
            self.max_depth = max(self.max_depth, depth + 1)
            level = 0 if depth == 1 else 1
            widths[level] = max(widths[level], len(options))
            node = len(metadata)
            metadata.append((len(tokens), len(options), len(overflow_columns)))
            tokens.extend(options)
            children.extend(targets)
            for token in options[self._LOCAL_WIDTH:]:
                overflow_columns.append(overflow_ids.setdefault(token, len(overflow_ids)))
            return node

        visit(())
        self._metadata = torch.tensor(metadata, dtype=torch.long, device=device)
        self._tokens = torch.tensor(tokens, dtype=torch.long, device=device)
        self._children = torch.tensor(children, dtype=torch.long, device=device)
        self._overflow_ids = torch.tensor(list(overflow_ids), dtype=torch.long, device=device)
        self._overflow_columns = torch.tensor(overflow_columns, dtype=torch.long, device=device)
        self._widths = widths
        self._columns = torch.arange(max(widths), device=device)

    @torch.no_grad()
    def sample(self, hidden, weight, nodes, *, root=False, depth=None):
        """Return one token and one next node per row without a host read.

        Pass root=True at prefill, then depth=1 at the first decoder step
        and depth>=2 afterwards. Omitting depth uses the global width bound.
        Finished rows return EOS and preserve the original terminal ID.
        """
        done = nodes < 0
        if root:
            scores = F.linear(hidden, weight.index_select(0, self._root_ids))
            choice = _draw(scores)
            token = self._root_ids.index_select(0, choice).masked_fill(done, self.eos_id)
            child = self._root_children.index_select(0, choice)
            return token, torch.where(done, nodes, child)

        starts, sizes, overflow = self._metadata.index_select(0, nodes.clamp_min(0)).unbind(dim=1)
        width = max(self._widths) if depth is None else self._widths[0 if depth == 1 else 1]
        columns = self._columns[:width]
        local = columns[:self._LOCAL_WIDTH]
        # Read only K head rows per example, then do B small matrix-vector
        # products. Padding points at the sentinel edge and is masked below.
        edge = (starts[:, None] + local).masked_fill(local >= sizes[:, None], 0)
        ids = self._tokens.index_select(0, edge.flatten())
        rows = weight.index_select(0, ids).view(nodes.size(0), local.size(0), -1)
        scores = torch.bmm(rows, hidden.unsqueeze(-1)).squeeze(-1)
        if width > self._LOCAL_WIDTH:
            # For unusually broad nodes, project the distinct overflow tokens
            # once per batch instead of gathering [B, max_degree, hidden].
            extra = columns[self._LOCAL_WIDTH:]
            offsets = (overflow[:, None] + extra - self._LOCAL_WIDTH).masked_fill(extra >= sizes[:, None], 0)
            indices = self._overflow_columns.index_select(0, offsets.flatten()).view_as(offsets)
            projected = F.linear(hidden, weight.index_select(0, self._overflow_ids))
            scores = torch.cat((scores, projected.gather(1, indices)), dim=1)
        choice = _draw(scores.masked_fill_(columns >= sizes[:, None], -torch.inf))
        chosen = starts + choice
        token = self._tokens.index_select(0, chosen)
        child = self._children.index_select(0, chosen)
        return token, torch.where(done, nodes, child)

    def to_paths(self, nodes):
        """Recover the complete titles, including forced tails, in one copy."""
        values = nodes.tolist()
        if any(node >= 0 for node in values):
            raise ValueError("Some train-trie paths are still unresolved")
        return [self._paths[-node - 1] for node in values]
