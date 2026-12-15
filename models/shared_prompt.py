"""One Qwen2 decoder pass for a common prompt and two independent answers."""

import torch


def shared_hidden(decoder, ids, starts, actions, supervised):
    """Return hidden states predicting logged labels and sampled actions.

    Both inputs use right padding. The first prediction of either branch
    reads the same last prompt token. Later sampled tokens can see the
    prompt and their own prefix only. The final action needs no input slot.
    """
    batch, width = ids.shape
    split = width - 1
    steps = actions.shape[1]
    packed = torch.cat((ids[:, :-1], actions[:, :-1]), dim=1)
    # Keep the SDPA mask row stride aligned for efficient CUDA kernels.
    pad = -packed.size(1) % 8
    if pad:
        packed = torch.nn.functional.pad(packed, (0, pad))
    idx = torch.arange(packed.size(1), device=ids.device)
    branch = idx >= split
    pos = torch.where(branch, starts[:, None] + (idx - split), idx)
    causal = idx[:, None] >= idx[None, :]
    # Every active query sees at least itself. Padding is strictly after
    # the active tokens in each branch, so it needs no separate key mask.
    allowed = causal & (~branch[:, None] | branch[None, :] | (idx < starts[:, None, None]))
    hidden = decoder(input_ids=packed, attention_mask=allowed[:, None], position_ids=pos,
                     use_cache=False, return_dict=True).last_hidden_state
    logged = hidden[supervised[:, 0], supervised[:, 1]]
    rows = torch.arange(batch, device=ids.device)
    first = hidden[rows, starts - 1].unsqueeze(1)
    sampled = torch.cat((first, hidden[:, split:split + steps - 1]), dim=1)
    return logged, sampled
