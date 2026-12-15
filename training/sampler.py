"""Exact sampling on the train trie for a Qwen2 causal LM."""

import torch
from torch.nn import functional as F


def _sample_branches(hidden, weight, choices):
    """Project just the union of next-token choices and normalize per row."""
    # At the root all prompts use the same (large) token list.
    shared = all(tokens is choices[0] for tokens in choices)
    if shared:
        candidates = choices[0]
    else:
        candidates = list(dict.fromkeys(token for tokens in choices for token in tokens))
    ids = torch.tensor(candidates, dtype=torch.long, device=hidden.device)
    scores = F.linear(hidden, weight.index_select(0, ids)).float()
    if not shared:
        allowed = [set(tokens) for tokens in choices]
        mask = [[token in row for token in candidates] for row in allowed]
        scores.masked_fill_(~torch.tensor(mask, device=hidden.device), -torch.inf)
    indices = torch.multinomial(scores.softmax(dim=-1), num_samples=1)
    return ids[indices.flatten()].tolist()


@torch.no_grad()
def sample_trie_paths(model, prompt_ids, prompt_mask, trie, eos_id):
    """Draw paths including EOS. Return None if the normal generator is needed.

    Qwen2's logits are a bias-free linear projection. LoRA inside its decoder
    remains active. A modified output head must use the regular generator.
    This shortcut applies only to sampling conditioned on the train support.
    The training losses still require probabilities over the full vocabulary.
    """
    backbone = model.backbone
    if getattr(getattr(backbone, "config", None), "model_type", None) != "qwen2":
        return None
    head = backbone.get_output_embeddings()
    if type(head) is not torch.nn.Linear or head.bias is not None:
        return None

    decoder = backbone.get_decoder()
    was_training = model.training
    model.eval()
    try:
        paths = [()] * len(prompt_ids)
        mask = prompt_mask
        inputs = prompt_ids
        cache = None
        cached_depth = 0
        while True:
            # A single legal action has conditional probability 1. Include it
            # in the sampled path, but only decode it if another branch follows.
            pending = []
            for row, path in enumerate(paths):
                while not path or path[-1] != eos_id:
                    options = trie[path]
                    if len(options) > 1:
                        pending.append(row)
                        break
                    path += (options[0],)
                paths[row] = path
            if not pending:
                return paths

            # Advance the whole KV cache to the next decision in *any* row.
            # Rows that have finished can consume dummy EOS tokens.
            depth = min(len(paths[row]) for row in pending)
            if depth > cached_depth:
                width = depth - cached_depth
                chunk = [(path[cached_depth:depth] + (eos_id,) * width)[:width] for path in paths]
                tokens = prompt_ids.new_tensor(chunk)
                inputs = torch.cat((prompt_ids, tokens), dim=1) if cache is None else tokens
                mask = F.pad(mask, (0, width), value=1)
                cached_depth = depth
            positions = mask.long().cumsum(dim=1) - 1
            positions.masked_fill_(mask == 0, 0)
            output = decoder(
                input_ids=inputs, attention_mask=mask, position_ids=positions[:, -inputs.size(1):],
                past_key_values=cache, use_cache=True, return_dict=True,
            )
            cache = output.past_key_values
            rows = [row for row in pending if len(paths[row]) == depth]
            hidden = output.last_hidden_state[:, -1]
            if len(rows) < len(paths):
                hidden = hidden[rows]
            actions = _sample_branches(hidden, head.weight, [trie[paths[row]] for row in rows])
            for row, action in zip(rows, actions):
                paths[row] += (action,)
    finally:
        model.train(was_training)
