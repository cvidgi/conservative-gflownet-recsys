"""Sample train-title trajectories and prepare the inputs for the Flow loss."""

import math
from collections import defaultdict

import torch
from transformers import GenerationConfig

from decoding import build_trie
from models import FlowBatch


class FlowBatchBuilder:
    """Use a fixed train reward table and sample one trajectory per prompt."""

    def __init__(self, tokenizer, item_tokens, train_counts, *, max_length=1024):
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

    @staticmethod
    def _support_mask(trie, paths, steps, vocab_size, device):
        rows, positions, tokens = [], [], []
        for row, path in enumerate(paths):
            for step in range(len(path)):
                allowed = trie[path[:step]]
                rows.extend([row] * len(allowed))
                positions.extend([step] * len(allowed))
                tokens.extend(allowed)
        mask = torch.zeros((len(paths), steps, vocab_size), dtype=torch.bool, device=device)
        indices = tuple(
            torch.tensor(values, dtype=torch.long, device=device)
            for values in (rows, positions, tokens)
        )
        mask[indices] = True
        return mask

    def __call__(self, model, batch):
        prompt_ids = batch["prompt_input_ids"]
        prompt_mask = batch["prompt_attention_mask"]
        if prompt_ids.shape[1] + self.max_item_length > self.max_length:
            raise ValueError("Flow prompts must reserve max_item_length tokens in max_length for the sampled title")

        prompts = [
            [token for token, active in zip(row, mask) if active]
            for row, mask in zip(prompt_ids.tolist(), prompt_mask.tolist())
        ]
        if any(not prompt for prompt in prompts):
            raise ValueError("Each Flow trajectory needs at least one prompt token")

        paths = self._sample_paths(model, prompt_ids, prompt_mask)
        sequences = [prompt + list(path) for prompt, path in zip(prompts, paths)]
        width = max(map(len, sequences))
        steps = max(map(len, paths))
        device = prompt_ids.device

        input_ids = prompt_ids.new_tensor([row + [self.pad_id] * (width - len(row)) for row in sequences])
        attention_mask = prompt_mask.new_tensor([[1] * len(row) + [0] * (width - len(row)) for row in sequences])
        flow_rows = [
            [self.log_flows[path[:step]] for step in range(len(path) + 1)] + [0.0] * (steps - len(path))
            for path in paths
        ]
        log_flows = torch.tensor(flow_rows, dtype=torch.float32, device=device)

        train_mask = catalog_mask = None
        if model.alpha_invalid > 0 or model.alpha_new > 0:
            vocab_size = model.backbone.get_output_embeddings().weight.shape[0]
            train_mask = self._support_mask(self.train_trie, paths, steps, vocab_size, device)
            # With equal penalties, only the total probability outside train matters.
            catalog_mask = train_mask
            if model.alpha_invalid != model.alpha_new:
                catalog_mask = self._support_mask(self.catalog_trie, paths, steps, vocab_size, device)

        return FlowBatch(
            input_ids=input_ids, attention_mask=attention_mask,
            response_starts=prompt_ids.new_tensor([len(prompt) for prompt in prompts]),
            log_flows=log_flows, lengths=prompt_ids.new_tensor([len(path) for path in paths]),
            train_mask=train_mask, catalog_mask=catalog_mask,
        )
