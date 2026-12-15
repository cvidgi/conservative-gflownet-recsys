"""Qwen2 train-trie generation using a reusable KV cache and optional CUDA graph."""

import torch
from transformers import StaticCache

from .device_trie import DeviceTrie


class _PromptCache(StaticCache):
    """Write all prompt K/Vs, but attend only to the actual prompt at prefill."""

    prefill = False

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        stored = super().update(key_states, value_states, layer_idx, cache_kwargs)
        if self.prefill:
            return key_states, value_states
        return stored


class StaticDecoder:
    """Keep tensor addresses fixed across single-token decoding calls.

    The logical RoPE position differs across left-padded rows. The position
    in the physical cache is shared. Only valid keys from this call are
    visible, even when the previous batch used a longer prompt.
    """

    def __init__(self, decoder, ids, capacity, *, cuda_graphs=False):
        self.decoder = decoder
        self.cache = _PromptCache(config=decoder.config, max_cache_len=capacity)
        self.batch = ids.size(0)
        self.ids = ids.new_empty((self.batch, 1))
        self.position_ids = torch.empty_like(self.ids)
        self.cache_position = ids.new_empty(1)
        self.mask = torch.empty((self.batch, 1, 1, capacity), dtype=torch.bool, device=ids.device)
        self.cuda_graphs = cuda_graphs
        self.graph = None
        self.checks_remaining = 2 if cuda_graphs else 0

    def prefill(self, ids, mask):
        width = ids.size(1)
        self.check_replay = self.checks_remaining > 0
        self.mask.zero_()
        self.mask[:, 0, 0, :width].copy_(mask)
        self.cache_position.fill_(width)
        self.position_ids.copy_(mask.sum(1, keepdim=True))
        positions = (mask.long().cumsum(1) - 1).clamp_min_(0)
        idx = torch.arange(width, device=ids.device)
        allowed = (idx[:, None] >= idx[None, :]) & mask[:, None, None, :].bool()
        self.cache.prefill = True
        try:
            output = self.decoder(input_ids=ids, attention_mask=allowed, position_ids=positions,
                                  cache_position=idx, past_key_values=self.cache, use_cache=True, return_dict=True)
            return output.last_hidden_state[:, -1]
        finally:
            self.cache.prefill = False

    def _forward(self):
        return self.decoder(input_ids=self.ids, attention_mask=self.mask, position_ids=self.position_ids,
                            cache_position=self.cache_position, past_key_values=self.cache,
                            use_cache=True, return_dict=True).last_hidden_state[:, -1]

    def _capture(self):
        # Repeated warmup writes the same token into the same slot. Sampling
        # stays outside capture, so warmup never advances the random stream.
        with torch.cuda.device(self.ids.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._forward()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.hidden = self._forward()
            self.graph = graph

    def step(self, tokens):
        self.ids.copy_(tokens[:, None])
        self.mask.index_fill_(3, self.cache_position, True)
        if self.cuda_graphs:
            if self.graph is None:
                self._capture()
            self.graph.replay()
            hidden = self.hidden
            if self.check_replay:
                # Check once at capture and again after the optimizer has
                # changed the adapters. Both calls overwrite the same KV slot.
                torch.testing.assert_close(
                    hidden, self._forward(),
                    msg=lambda diff: f"CUDA graph decoder mismatch. Retry with --device-trie only. {diff}",
                )
                self.checks_remaining -= 1
                self.check_replay = False
        else:
            hidden = self._forward()
        self.cache_position.add_(1)
        self.position_ids.add_(1)
        return hidden


class DeviceSampler:
    """Draw exact train titles and amortize the host completion check."""

    def __init__(self, model, ids, trie, eos_id, max_length, *, cuda_graphs=False):
        config = model.config
        if (config.model_type != "qwen2" or config._attn_implementation != "sdpa"
                or getattr(model.backbone.get_decoder(), "has_sliding_layers", False)):
            raise ValueError("--device-trie requires Qwen2 with full SDPA attention")
        head = model.backbone.get_output_embeddings()
        if type(head) is not torch.nn.Linear or head.bias is not None:
            raise ValueError("--device-trie requires an unmodified bias-free output head")
        if cuda_graphs and not ids.is_cuda:
            raise ValueError("--cuda-graphs requires CUDA")
        self.trie = DeviceTrie(trie, eos_id, ids.device)
        self.capacity = max_length
        self.decode = StaticDecoder(model.backbone.get_decoder(), ids, max_length, cuda_graphs=cuda_graphs)

    @torch.no_grad()
    def __call__(self, model, ids, mask):
        decode = self.decode
        if ids.size(0) != decode.batch:
            # A short last update should not destroy the steady-state graph.
            decode = StaticDecoder(decode.decoder, ids, self.capacity)
        if ids.size(1) + self.trie.max_depth - 1 > self.capacity:
            raise ValueError("Prompt and train-trie decisions exceed the static cache capacity")
        weight = model.backbone.get_output_embeddings().weight
        was_training = model.training
        model.eval()
        try:
            hidden = decode.prefill(ids, mask)
            nodes = ids.new_full((len(ids),), self.trie.initial)
            tokens, nodes = self.trie.sample(hidden, weight, nodes, root=True)
            for depth in range(1, self.trie.max_depth):
                # Finished rows remain terminal. Copy only one scalar every
                # four decisions, never one token list per decoder call.
                if depth % 4 == 0 and bool((nodes < 0).all()):
                    break
                hidden = decode.step(tokens)
                tokens, nodes = self.trie.sample(hidden, weight, nodes, depth=depth)
            return self.trie.to_paths(nodes)
        finally:
            model.train(was_training)
