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


@torch.no_grad()
def beam_recommend(
    model, prompt_ids, prompt_mask, item_by_path, *, k, num_beams, max_new_tokens,
    eos_token_id, pad_token_id, trie=None,
):
    width = prompt_ids.shape[1]
    allowed = None if trie is None else (
        lambda _, ids: trie.get(tuple(ids[width:].tolist()), [eos_token_id])
    )
    sequences = model.generate(
        prompt_ids, prompt_mask, num_beams=num_beams, num_return_sequences=k,
        max_new_tokens=max_new_tokens, do_sample=False, length_penalty=0.0,
        eos_token_id=eos_token_id, pad_token_id=pad_token_id,
        prefix_allowed_tokens_fn=allowed,
    )
    items = [parse_item(row, eos_token_id, item_by_path) for row in sequences[:, width:].tolist()]
    return [items[start:start + k] for start in range(0, len(items), k)]


@torch.no_grad()
def score_catalog(backbone, prompt_ids, paths, *, chunk_size=32):
    device = next(backbone.parameters()).device
    prompt = torch.tensor([list(prompt_ids)], device=device).expand(chunk_size, -1)
    cache = backbone.get_decoder()(input_ids=prompt[:, :-1], use_cache=True).past_key_values
    scores = []
    for start in range(0, len(paths), chunk_size):
        chunk = paths[start:start + chunk_size]
        lengths = torch.tensor([len(path) for path in chunk], device=device)
        width = int(lengths.max())
        rows = [list(path) + [path[-1]] * (width - len(path)) for path in chunk]
        rows += [rows[-1]] * (chunk_size - len(rows))
        targets = torch.tensor(rows, device=device)
        inputs = torch.cat((prompt[:, -1:], targets[:, :-1]), dim=1)
        logits = backbone(input_ids=inputs, past_key_values=cache, use_cache=True).logits.float()
        cache.crop(len(prompt_ids) - 1)
        log_probs = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - logits.logsumexp(-1)
        active = torch.arange(width, device=device) < lengths.unsqueeze(1)
        scores.append(torch.where(active, log_probs[:len(chunk)], 0.0).sum(dim=1))
    return torch.cat(scores)
