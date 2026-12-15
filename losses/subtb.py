"""SubTB and linear conservative objectives on a token-prefix tree.

The backward policy is one: every nonempty prefix has a unique parent.
Inputs contain only generated item tokens, with no prompt positions. Flows
are supplied by the caller; this module does not learn a separate flow head.
"""

import math
from typing import Optional

import torch
from torch import Tensor

from .support import SparseSupport


def two_level_subtb_loss(
    logits: Tensor,
    actions: Tensor,
    log_flows: Tensor,
    train_mask: Optional[Tensor] = None,
    catalog_mask: Optional[Tensor] = None,
    lengths: Optional[Tensor] = None,
    *,
    support: Optional[SparseSupport] = None,
    active_indices: Optional[Tensor] = None,
    alpha_invalid: float = 1.0,
    alpha_new: float = 0.0,
    length_weight: float = 1.0,
    reduction: str = "mean",
) -> Tensor:
    """SubTB plus linear penalties outside the catalog and train support.

    Inputs: unmasked logits [B,T,V], int64 actions [B,T], log flows [B,T+1],
    boolean support masks [B,T,V], and optional int64 trajectory lengths [B].
    For trie sampling, pass support from SupportBuilder in place of both masks.
    With active_indices (flat row-major valid positions), supply logits
    [sum(lengths), V]. Only the scalar loss terms are padded back to [B,T].
    True in a support mask means allowed. The caller supplies matching shapes
    and devices, finite active values, lengths in 1..T, nonnegative penalty
    weights, positive length_weight, and actions belonging to train support.
    Include termination tokens in actions; the final active log flow is the
    terminal log reward. Right padding is ignored.

    Each subtrajectory (i,j) contributes its squared log-balance residual plus
    state penalties i..j, including j when nonterminal (CFlower Eq. 9).
    Terminal penalty is zero. Average subtrajectories with weights
    length_weight**(j-i), then apply reduction: "none", "mean", or "sum".

    This is the flow part of SFT + beta * flow_loss. Arithmetic uses at least
    float32 and preserves float64; there is no separate learned flow head.
    """
    batch, steps = actions.shape
    if lengths is None:
        lengths = torch.full((batch,), steps, dtype=torch.long, device=logits.device)

    positions = torch.arange(steps, device=logits.device)
    valid_steps = positions.unsqueeze(0) < lengths.unsqueeze(1)
    safe_actions = torch.where(valid_steps, actions, 0)
    conservative = alpha_invalid > 0 or alpha_new > 0
    if support is not None and (train_mask is not None or catalog_mask is not None):
        raise ValueError("Provide either sparse support or dense masks")
    if conservative and support is None:
        if train_mask is None or catalog_mask is None:
            raise ValueError("nonzero penalties require both train_mask and catalog_mask")
        if (train_mask & ~catalog_mask & valid_steps.unsqueeze(-1)).any():
            raise ValueError("train_mask must be a subset of catalog_mask on active steps")

    dtype = torch.promote_types(logits.dtype, log_flows.dtype)
    if dtype in (torch.float16, torch.bfloat16):
        dtype = torch.float32

    valid_states = torch.arange(steps + 1, device=logits.device).unsqueeze(0) <= lengths.unsqueeze(1)
    safe_log_flows = torch.where(valid_states, log_flows.to(dtype), 0.0)

    if active_indices is None:
        # Mask padding before promotion, avoiding a second [B,T,V] FP32 copy.
        log_probs = torch.where(valid_steps.unsqueeze(-1), logits, 0.0).log_softmax(dim=-1, dtype=dtype)
        action_log_probs = log_probs.gather(-1, safe_actions.unsqueeze(-1)).squeeze(-1)
        action_log_probs = torch.where(valid_steps, action_log_probs, 0.0)
    else:
        if conservative and support is None:
            raise ValueError("Compact logits with penalties require sparse support")
        log_probs = logits.log_softmax(dim=-1, dtype=dtype)
        active_actions = actions.flatten().index_select(0, active_indices)
        selected = log_probs.gather(1, active_actions[:, None]).squeeze(1)
        action_log_probs = selected.new_zeros(batch * steps).scatter_(0, active_indices, selected).view(batch, steps)
    zero = log_probs.new_zeros((batch, 1))
    path_prefix = torch.cat((zero, action_log_probs.cumsum(dim=1)), dim=1)
    potential = safe_log_flows - path_prefix

    start, end = torch.triu_indices(steps + 1, steps + 1, offset=1, device=logits.device)
    valid_pairs = end.unsqueeze(0) <= lengths.unsqueeze(1)
    residual = torch.where(valid_pairs, potential[:, start] - potential[:, end], 0.0)
    pair_losses = residual.square()

    if conservative and support is not None:
        if active_indices is None:
            state_penalty = support.penalty(log_probs, safe_log_flows[:, :-1], alpha_invalid, alpha_new)
            state_penalty = state_penalty.masked_fill(~valid_steps, 0.0)
        else:
            active_flows = safe_log_flows[:, :-1].flatten().index_select(0, active_indices)
            penalty = support.penalty(log_probs, active_flows, alpha_invalid, alpha_new,
                                      offsets=lengths.cumsum(0) - lengths)
            state_penalty = penalty.new_zeros(batch * steps).scatter_(0, active_indices, penalty).view(batch, steps)
    elif conservative:
        state_penalty = log_probs.new_zeros((batch, steps))
        log_edge_flows = log_probs + safe_log_flows[:, :-1].unsqueeze(-1)
        for coefficient, region in (
            (alpha_invalid, ~catalog_mask),
            (alpha_new, catalog_mask & ~train_mask),
        ):
            if coefficient == 0:
                continue
            region = region & valid_steps.unsqueeze(-1)
            # Combine F, P and alpha in log space before exponentiating; never
            # form exp(log F) * 0, or exponentiate supported edges unnecessarily.
            weighted_log_flow = (log_edge_flows + math.log(coefficient)).masked_fill(~region, -torch.inf)
            state_penalty = state_penalty + weighted_log_flow.exp().sum(dim=-1)
    if conservative:
        # Prefix sums over T+1 states, with a zero terminal/padded penalty.
        state_penalty = torch.cat((state_penalty, zero), dim=1)
        penalty_prefix = torch.cat((zero, state_penalty.cumsum(dim=1)), dim=1)
        pair_penalty = penalty_prefix[:, end + 1] - penalty_prefix[:, start]
        pair_losses = pair_losses + pair_penalty

    log_weights = (end - start).to(dtype).unsqueeze(0) * math.log(length_weight)
    log_weights = log_weights.expand(batch, -1).masked_fill(~valid_pairs, -torch.inf)
    weights = log_weights.softmax(dim=1)
    per_trajectory = (weights * pair_losses).sum(dim=1)
    reductions = {"none": lambda value: value, "mean": torch.mean, "sum": torch.sum}
    return reductions[reduction](per_trajectory)


def subtb_loss(
    logits: Tensor,
    actions: Tensor,
    log_flows: Tensor,
    lengths: Optional[Tensor] = None,
    *,
    length_weight: float = 1.0,
    reduction: str = "mean",
) -> Tensor:
    """Plain SubTB: the shared objective with both conservative weights zero."""
    return two_level_subtb_loss(
        logits, actions, log_flows, lengths=lengths,
        alpha_invalid=0.0, alpha_new=0.0,
        length_weight=length_weight, reduction=reduction,
    )


def csubtb_loss(
    logits: Tensor,
    actions: Tensor,
    log_flows: Tensor,
    train_mask: Tensor,
    lengths: Optional[Tensor] = None,
    *,
    alpha: float = 1.0,
    length_weight: float = 1.0,
    reduction: str = "mean",
) -> Tensor:
    """CSubTB: one weight alpha for all flow outside the train support.

    Equal weights make the catalog partition irrelevant. Passing train_mask
    as both supports expresses the same objective without another catalog mask.
    """
    return two_level_subtb_loss(
        logits, actions, log_flows,
        train_mask=train_mask, catalog_mask=train_mask, lengths=lengths,
        alpha_invalid=alpha, alpha_new=alpha,
        length_weight=length_weight, reduction=reduction,
    )
