import torch


def build_trie(paths):
    trie = {}
    for path in paths:
        path = tuple(path)
        for index in range(len(path)):
            trie.setdefault(path[:index], set()).add(path[index])
    return {prefix: sorted(tokens) for prefix, tokens in trie.items()}


def parse_item(tokens, eos_token_id, item_by_path):
    tokens = list(tokens)
    if eos_token_id not in tokens:
        return None
    return item_by_path.get(tuple(tokens[:tokens.index(eos_token_id) + 1]))


class CatalogConstraint:
    """Apply the catalog trie to all beams with one prefix transfer per step."""

    def __init__(self, trie, width, eos):
        self.trie, self.width, self.eos = trie, width, eos

    def __call__(self, input_ids, scores):
        # Preserve original log probabilities. Renormalization would change
        # the ranking between beams with different allowed continuations.
        result = torch.full_like(scores, -torch.inf)
        if input_ids.size(1) == self.width:
            ids = input_ids.new_tensor(self.trie[()])
            return result.index_copy_(1, ids, scores.index_select(1, ids))
        rows, tokens = [], []
        for i, prefix in enumerate(input_ids[:, self.width:].tolist()):
            allowed = self.trie.get(tuple(prefix), [self.eos])
            rows.extend([i] * len(allowed))
            tokens.extend(allowed)
        coords = input_ids.new_tensor([rows, tokens]).unbind()
        result[coords] = scores[coords]
        return result


@torch.no_grad()
def beam_recommend(
    model, prompt_ids, prompt_mask, item_by_path, *, k, num_beams, max_new_tokens,
    eos_token_id, pad_token_id, trie=None,
):
    width = prompt_ids.shape[1]
    processors = None if trie is None else [CatalogConstraint(trie, width, eos_token_id)]
    sequences = model.generate(
        prompt_ids, prompt_mask, num_beams=num_beams, num_return_sequences=k,
        max_new_tokens=max_new_tokens, do_sample=False, length_penalty=0.0,
        eos_token_id=eos_token_id, pad_token_id=pad_token_id,
        logits_processor=processors,
    )
    items = [parse_item(row, eos_token_id, item_by_path) for row in sequences[:, width:].tolist()]
    return [items[start:start + k] for start in range(0, len(items), k)]


@torch.no_grad()
def score_catalog(backbone, prompt_ids, paths, *, chunk_size=32):
    return torch.cat(list(_score_chunks(backbone, prompt_ids, paths, chunk_size)))


def _score_chunks(backbone, prompt_ids, paths, chunk_size, *, above=None):
    device = next(backbone.parameters()).device
    prompt = torch.tensor([list(prompt_ids)], device=device)
    prefill = backbone(input_ids=prompt, use_cache=True, logits_to_keep=1)
    first = prefill.logits[0, -1].float().log_softmax(-1)
    if above is not None:
        possible = (first > above).tolist()
        paths = [path for path in paths if possible[path[0]]]
        if not paths:
            return
    cache = prefill.past_key_values
    cache.batch_repeat_interleave(chunk_size)
    for start in range(0, len(paths), chunk_size):
        chunk = paths[start:start + chunk_size]
        width = max(map(len, chunk))
        rows = [list(path) + [path[-1]] * (width - len(path)) for path in chunk]
        rows += [rows[-1]] * (chunk_size - len(rows))
        targets = torch.tensor(rows, device=device)
        logits = backbone(input_ids=targets[:, :-1], past_key_values=cache, use_cache=True).logits
        cache.crop(len(prompt_ids))
        log_probs = logits.log_softmax(-1, dtype=torch.float32).gather(-1, targets[:, 1:, None]).squeeze(-1)
        del logits
        lengths = torch.tensor([len(path) for path in chunk], device=device)
        active = torch.arange(1, width, device=device) < lengths.unsqueeze(1)
        yield first[targets[:len(chunk), 0]] + torch.where(active, log_probs[:len(chunk)], 0.0).sum(dim=1)


@torch.no_grad()
def catalog_rank_at_k(backbone, prompt_ids, paths, target, candidates, *, k, chunk_size):
    probes = list(dict.fromkeys([target, *candidates]))
    scores = score_catalog(backbone, prompt_ids, probes, chunk_size=min(chunk_size, len(probes)))
    better = int((scores[1:] > scores[0]).sum())
    if better >= k:
        return None
    checked = set(probes)
    remaining = [path for path in paths if path not in checked]
    for chunk in _score_chunks(backbone, prompt_ids, remaining, chunk_size, above=scores[0]):
        better += int((chunk > scores[0]).sum())
        if better >= k:
            return None
    return better + 1
