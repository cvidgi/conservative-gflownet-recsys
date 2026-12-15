"""One LLM backbone with SFT, SubTB, or conservative flow training."""

from dataclasses import dataclass
from inspect import signature
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from losses import two_level_subtb_loss
from losses.support import SparseSupport
from .shared_prompt import shared_hidden


@dataclass
class FlowBatch:
    """Tokenized prompts followed by sampled item trajectories.

    input_ids and attention_mask: [B, S], using real vocabulary IDs for padding.
    response_starts: int64 [B], index of the first item token in the padded
    sequence; must be >= 1 because its preceding token predicts that action.
    log_flows: [B, T+1], including initial flow and terminal log reward.
    lengths: int64 [B], number of item actions, including termination tokens;
    defaults to T. Item tokens are contiguous and padded only on the right.
    Support masks: bool [B, T, V], aligned with states before each item action.
    """

    input_ids: Tensor
    attention_mask: Tensor
    response_starts: Tensor
    log_flows: Tensor
    lengths: Optional[Tensor] = None
    train_mask: Optional[Tensor] = None
    catalog_mask: Optional[Tensor] = None
    support: Optional[SparseSupport] = None
    active_indices: Optional[Tensor] = None  # flat row-major indices of real (row, step) pairs


class LLMRecommender(nn.Module):
    """A causal LM trained with loss = SFT + beta * two_level_SubTB.

    beta=0 gives SFT; zero alphas give plain SubTB; equal alphas give CSubTB.
    Rewards, flows, trajectory sampling and catalog decoding are supplied by
    other components, not learned or constructed inside this model.
    """

    def __init__(
        self,
        backbone: nn.Module,
        *,
        beta: float = 1.0,
        alpha_invalid: float = 1.0,
        alpha_new: float = 0.1,
        length_weight: float = 1.0,
    ):
        super().__init__()
        self.backbone = backbone
        self.config = backbone.config
        self._supports_suffix = "logits_to_keep" in signature(backbone.forward).parameters
        self.beta = beta
        self.alpha_invalid = alpha_invalid
        self.alpha_new = alpha_new
        self.length_weight = length_weight
        self.share_prompt = False
        self._compiled_forward = None

    def configure_training(self, *, share_prompt=False, compile_backend=None):
        """Compile only differentiable training calls. Keep generate/save eager."""
        self.share_prompt = share_prompt
        if share_prompt:
            if (self.config.model_type != "qwen2" or self.config._attn_implementation != "sdpa"
                    or getattr(self.backbone.get_decoder(), "has_sliding_layers", False)):
                raise ValueError("--share-prompt requires Qwen2 with full SDPA attention")
            forward = self.backbone.get_decoder().forward
        else:
            forward = self.backbone.forward
        self._compiled_forward = (
            torch.compile(forward, backend=compile_backend, dynamic=True) if compile_backend else None
        )

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        **model_kwargs,
    ):
        """Load a backbone and construct this recommender variant.

        Loss coefficients go to the recommender; other options go to the
        Hugging Face loader (dtype, device_map, local_files_only, etc.).
        """
        from transformers import AutoModelForCausalLM

        loss_kwargs = {}
        for name in ("beta", "alpha_invalid", "alpha_new", "alpha", "length_weight"):
            if name in model_kwargs:
                loss_kwargs[name] = model_kwargs.pop(name)
        backbone = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        return cls(backbone, **loss_kwargs)

    def _forward_backbone(self, input_ids, attention_mask, labels=None, *, first_logit=None):
        options = {}
        if first_logit is not None:
            # The last input predicts no supervised token. Keep the entire
            # context for attention, but project only answer predictors to V.
            input_ids = input_ids[:, :-1]
            attention_mask = attention_mask[:, :-1]
            options["logits_to_keep"] = input_ids.size(1) - first_logit
        # Explicit positions keep real tokens aligned when prompts are left padded.
        position_ids = attention_mask.long().cumsum(dim=-1) - 1
        position_ids = position_ids.masked_fill(attention_mask == 0, 0)
        forward = self.backbone
        if self.training and not self.share_prompt and self._compiled_forward is not None:
            forward = self._compiled_forward
        return forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            labels=labels,
            use_cache=False,
            return_dict=True,
            **options,
        )

    def _flow_loss(self, batch: FlowBatch, logits: Tensor, first_logit: int = 0) -> Tensor:
        batch_size, states = batch.log_flows.shape
        steps = states - 1
        lengths = batch.lengths
        if lengths is None:
            lengths = torch.full((batch_size,), steps, dtype=torch.long, device=logits.device)

        positions = batch.response_starts.unsqueeze(1) + torch.arange(steps, device=logits.device)
        valid_steps = torch.arange(steps, device=logits.device).unsqueeze(0) < lengths.unsqueeze(1)
        positions = positions.masked_fill(~valid_steps, first_logit + 1)
        rows = torch.arange(batch_size, device=logits.device).unsqueeze(1)
        actions = batch.input_ids[rows, positions]
        # A token at position p is predicted by the causal logit at p-1.
        action_logits = logits[rows, positions - 1 - first_logit]
        return self._trajectory_loss(batch, action_logits, actions)

    def _trajectory_loss(self, batch, action_logits, actions, *, active_indices=None):
        return two_level_subtb_loss(
            action_logits, actions, batch.log_flows,
            train_mask=batch.train_mask, catalog_mask=batch.catalog_mask, support=batch.support,
            lengths=batch.lengths, active_indices=active_indices, alpha_invalid=self.alpha_invalid,
            alpha_new=self.alpha_new, length_weight=self.length_weight,
        )

    def _shared_losses(self, input_ids, labels, batch, supervised):
        # FlowBatchBuilder and the SFT collator use the very same prompt.
        # Gather predictor positions on CPU in the trainer to avoid a CUDA sync.
        if supervised is None:
            supervised = labels[:, 1:].ne(-100).nonzero()
        starts = batch.response_starts
        steps = batch.log_flows.shape[1] - 1
        indices = starts[:, None] + torch.arange(steps, device=input_ids.device)
        actions = batch.input_ids.gather(1, indices.clamp_max(batch.input_ids.size(1) - 1))
        decoder = self._compiled_forward or self.backbone.get_decoder()
        logged, sampled = shared_hidden(decoder, input_ids, starts, actions, supervised)
        # Project answer predictors only, in one GEMM for both objectives.
        sampled = sampled.flatten(0, 1)
        if batch.active_indices is not None:
            sampled = sampled.index_select(0, batch.active_indices)
        logits = self.backbone.get_output_embeddings()(torch.cat((logged, sampled)))
        targets = labels[supervised[:, 0], supervised[:, 1] + 1]
        # A single split backward concatenates gradients without two
        # full-vocabulary slice backward buffers.
        ce_logits, action_logits = logits.split([len(logged), len(sampled)])
        ce = F.cross_entropy(ce_logits.float(), targets)
        if batch.active_indices is None:
            action_logits = action_logits.view(*actions.shape, -1)
        flow = self._trajectory_loss(batch, action_logits, actions, active_indices=batch.active_indices)
        return {"loss": ce + self.beta * flow, "sft_loss": ce, "flow_loss": flow, "logits": None}

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
        flow_batch: Optional[FlowBatch] = None,
        *,
        loss_only: bool = False,
        supervised: Optional[Tensor] = None,
    ):
        """Return logits, total loss, SFT loss and flow loss.

        SFT inputs contain the logged prompt and next item. labels have the
        same shape as input_ids: item token IDs on the answer, -100 on prompt
        and padding. With loss_only=True, logits are omitted from the return
        value and compatible backbones project only the needed suffix. In
        eval mode this also permits computing CE without sampling trajectories.
        A separate flow_batch can contain trajectories sampled by the model.
        Omit labels and flow_batch for a forward pass returning only logits.
        """
        if loss_only and labels is None:
            raise ValueError("loss_only requires labels")
        if self.beta > 0 and labels is not None and flow_batch is None and (self.training or not loss_only):
            raise ValueError("flow_batch is required for training with beta > 0")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        use_flow = self.beta > 0 and flow_batch is not None
        if self.training and self.share_prompt and use_flow and loss_only:
            return self._shared_losses(input_ids, labels, flow_batch, supervised)
        if not self.training and self.share_prompt and not use_flow and loss_only:
            # Avoid projecting a long padded suffix on validation batches
            # with very different prompt lengths.
            hidden = self.backbone.get_decoder()(
                input_ids=input_ids[:, :-1], attention_mask=attention_mask[:, :-1], use_cache=False,
                return_dict=True,
            ).last_hidden_state
            rows, cols = labels[:, 1:].ne(-100).nonzero(as_tuple=True)
            logits = self.backbone.get_output_embeddings()(hidden[rows, cols])
            loss = F.cross_entropy(logits.float(), labels[rows, cols + 1])
            return {"loss": loss, "sft_loss": loss, "flow_loss": None, "logits": None}
        shared = use_flow and flow_batch.input_ids is input_ids and flow_batch.attention_mask is attention_mask
        flow_start = None
        if loss_only and self._supports_suffix:
            # The column of the first target in shifted labels is its logit position.
            start = int(labels[:, 1:].ne(-100).any(dim=0).int().argmax())
            if use_flow:
                flow_start = int(flow_batch.response_starts.min()) - 1
                if shared:
                    start = flow_start = min(start, flow_start)
            output = self._forward_backbone(input_ids, attention_mask, first_logit=start)
            sft_loss = F.cross_entropy(
                output.logits.float().flatten(0, 1), labels[:, start + 1:].reshape(-1), ignore_index=-100,
            )
        else:
            output = self._forward_backbone(input_ids, attention_mask, labels)
            sft_loss = output.loss
        flow_loss = None
        loss = sft_loss

        if use_flow:
            # Reuse the graph when both objectives use the exact same tensors.
            if shared:
                flow_output = output
            else:
                flow_output = self._forward_backbone(
                    flow_batch.input_ids, flow_batch.attention_mask, first_logit=flow_start,
                )
            flow_loss = self._flow_loss(flow_batch, flow_output.logits, flow_start or 0)
            loss = self.beta * flow_loss if sft_loss is None else sft_loss + self.beta * flow_loss

        return {"loss": loss, "logits": None if loss_only else output.logits,
                "sft_loss": sft_loss, "flow_loss": flow_loss}

    @torch.no_grad()
    def generate(self, input_ids: Tensor, attention_mask: Optional[Tensor] = None, **generation_kwargs):
        """Generate token IDs, including the prompt, using the backbone.

        Call model.eval() and pass prompt-only inputs. Catalog constraints use
        prefix_allowed_tokens_fn or logits_processor in generation_kwargs.
        """
        return self.backbone.generate(
            input_ids=input_ids, attention_mask=attention_mask, **generation_kwargs,
        )
