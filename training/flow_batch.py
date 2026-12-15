"""Sample train-title trajectories and prepare the inputs for the Flow loss."""

import math
from collections import defaultdict

import torch
from transformers import GenerationConfig

from decoding import build_trie
from losses.support import SupportBuilder
from models import FlowBatch
from .sampler import sample_trie_paths


class FlowBatchBuilder:
    """Use a fixed train reward table and sample one trajectory per prompt."""

    def __init__(self, tokenizer, item_tokens, train_counts, *, max_length=1024, fast_sampler=False,
                 device_trie=False, cuda_graphs=False):
        self.eos_id = tokenizer.eos_token_id
        self.pad_id = tokenizer.pad_token_id
        if self.eos_id is None:
            raise ValueError("The tokenizer must define eos_token_id for Flow trajectories")
        if self.pad_id is None:
            self.pad_id = self.eos_id

        paths = {item: tuple(path) for item, path in item_tokens.items()}
        if len(set(paths.values())) != len(paths) or any(
            len(path) < 2 or path[-1] != self.eos_id or self.eos_id in path[:-1]
            for path in paths.values()
        ):
            raise ValueError("Catalog paths must be unique nonempty titles followed by EOS")
        if any(not math.isfinite(count) or count < 0 for count in train_counts.values()):
            raise ValueError("Train counts must be finite and nonnegative")

        train_items = {item: count for item, count in train_counts.items() if count > 0}
        if train_items.keys() - paths.keys():
            raise ValueError("Every item with a positive train count must have a catalog token path")
        train_paths = {paths[item]: count for item, count in train_items.items()}
        if not train_paths:
            raise ValueError("Flow training requires at least one catalog item with a positive train count")
        self.train_trie = build_trie(train_paths)
        self.catalog_trie = build_trie(paths.values())
        self.support_builder = SupportBuilder(self.train_trie, self.catalog_trie)
        self.fast_sampler = fast_sampler
        self.device_trie = device_trie or cuda_graphs
        self.cuda_graphs = cuda_graphs
        self._device_sampler = None
        self.max_item_length = max(map(len, train_paths))
        self.max_length = max_length

        # A state's flow is the sum of rewards below it, including its own
        # reward when terminal. A common reward scale keeps F(root) equal to 1.
        prefix_counts = defaultdict(float)
        for path, count in train_paths.items():
            for length in range(len(path) + 1):
                prefix_counts[path[:length]] += count
        log_total = math.log(prefix_counts[()])
        self.log_flows = {prefix: math.log(count) - log_total for prefix, count in prefix_counts.items()}

    @torch.no_grad()
    def _sample_paths(self, model, prompt_ids, prompt_mask):
        if self.device_trie:
            from .static_decode import DeviceSampler

            if (self._device_sampler is None
                    or self._device_sampler.decode.decoder is not model.backbone.get_decoder()
                    or self._device_sampler.decode.ids.device != prompt_ids.device):
                self._device_sampler = DeviceSampler(model, prompt_ids, self.train_trie, self.eos_id,
                                                     self.max_length, cuda_graphs=self.cuda_graphs)
            return self._device_sampler(model, prompt_ids, prompt_mask)
        if self.fast_sampler:
            paths = sample_trie_paths(model, prompt_ids, prompt_mask, self.train_trie, self.eos_id)
            if paths is not None:
                return paths
        prompt_width = prompt_ids.shape[1]

        def allowed_tokens(_batch_id, token_ids):
            prefix = tuple(token_ids[prompt_width:].tolist())
            if self.eos_id in prefix:
                # Generation still processes finished rows while other rows continue.
                return [self.pad_id]
            return self.train_trie[prefix]

        config = GenerationConfig(
            do_sample=True, num_beams=1, top_k=0, top_p=1.0, temperature=1.0,
            max_new_tokens=self.max_item_length, eos_token_id=self.eos_id,
            pad_token_id=self.pad_id, return_dict_in_generate=False,
        )
        was_training = model.training
        model.eval()
        try:
            sequences = model.generate(
                prompt_ids, prompt_mask, generation_config=config, use_model_defaults=False,
                prefix_allowed_tokens_fn=allowed_tokens,
            )
        finally:
            model.train(was_training)

        paths = []
        for suffix in sequences[:, prompt_width:].tolist():
            if self.eos_id not in suffix:
                raise RuntimeError("The Flow sampler did not finish a train trajectory with EOS")
            path = tuple(suffix[:suffix.index(self.eos_id) + 1])
            if path not in self.log_flows:
                raise RuntimeError("The Flow sampler returned a trajectory outside train support")
            paths.append(path)
        return paths

    def sample_group(self, model, group, device):
        """One no-grad decode for an optimizer update. Weights stay fixed until step()."""
        width = max(batch["prompt_input_ids"].size(1) for batch in group)
        if width + self.max_item_length > self.max_length:
            raise ValueError("Not enough space for a sampled title")

        def left_pad(key, value):
            return torch.cat([
                torch.nn.functional.pad(batch[key], (width - batch[key].size(1), 0), value=value)
                for batch in group
            ]).to(device, non_blocking=True)

        paths = self._sample_paths(model, left_pad("prompt_input_ids", self.pad_id),
                                   left_pad("prompt_attention_mask", 0))
        offset, result = 0, []
        for batch in group:
            count = batch["input_ids"].size(0)
            result.append(paths[offset:offset + count])
            offset += count
        return result

    def __call__(self, model, batch, *, paths=None, profiler=None):
        prompt_ids = batch["prompt_input_ids"]
        prompt_mask = batch["prompt_attention_mask"]
        if prompt_ids.shape[1] + self.max_item_length > self.max_length:
            raise ValueError("Flow prompts must reserve max_item_length tokens in max_length for the sampled title")

        if paths is None:
            paths = self._sample_paths(model, prompt_ids, prompt_mask)
            if profiler is not None:
                profiler.mark("sampling")
        steps = max(map(len, paths))
        device = prompt_ids.device
        # Prompts are left padded for generation. Repack them on device to
        # match the right-padded SFT rows without a host round trip.
        starts = prompt_mask.sum(dim=1)
        lengths = prompt_ids.new_tensor([len(path) for path in paths])
        actions = prompt_ids.new_tensor([list(path) + [self.pad_id] * (steps - len(path)) for path in paths])
        width = prompt_ids.size(1) + steps
        positions = torch.arange(width, device=device).unsqueeze(0)
        offsets = (positions + prompt_ids.size(1) - starts[:, None]).clamp_max(width - 1)
        attention_mask = positions < (starts + lengths)[:, None]
        input_ids = torch.cat((prompt_ids, actions), dim=1).gather(1, offsets)
        input_ids.masked_fill_(~attention_mask, self.pad_id)
        flow_rows = [
            [self.log_flows[path[:step]] for step in range(len(path) + 1)] + [0.0] * (steps - len(path))
            for path in paths
        ]
        log_flows = torch.tensor(flow_rows, dtype=torch.float32, device=device)

        support = None
        active = None
        if model.share_prompt:
            # Already known on CPU. Avoid nonzero() and its CUDA synchronization.
            active = prompt_ids.new_tensor([i * steps + j for i, path in enumerate(paths) for j in range(len(path))])
        if model.alpha_invalid > 0 or model.alpha_new > 0:
            support = self.support_builder(paths, steps, device, same_penalty=model.alpha_invalid == model.alpha_new)

        return FlowBatch(
            input_ids=input_ids, attention_mask=attention_mask.long(), response_starts=starts,
            log_flows=log_flows, lengths=lengths, support=support, active_indices=active,
        )
