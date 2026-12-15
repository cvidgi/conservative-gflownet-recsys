"""Prompts, catalog token paths and SFT batches for the shared causal LM."""

from itertools import islice

import pandas as pd
import torch
from torch.utils.data import Dataset

from .amazon2018 import iter_jsonl


def build_prompt(history_titles) -> str:
    history = "\n".join(
        f"{index}. {title}" for index, title in enumerate(history_titles, 1)
    )
    return (
        "The user interacted with the following items in chronological order:\n"
        f"{history or '(no recorded interactions)'}\n\n"
        "Recommend the next item. Return only its exact title from the catalog, "
        "without explanations or additional text."
    )


def encode_prompt(tokenizer, history_titles) -> list[int]:
    prompt = build_prompt(history_titles)
    if getattr(tokenizer, "chat_template", None):
        return list(tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True, return_dict=False,
        ))
    return list(tokenizer.encode(prompt + "\nRecommendation:", add_special_tokens=True))


def encode_catalog(
    catalog: pd.DataFrame, tokenizer, *, max_item_tokens: int = 128,
) -> dict[int, tuple[int, ...]]:
    """Encode complete titles with EOS; reject invalid or ambiguous token paths."""
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("The tokenizer must define eos_token_id")
    paths = {
        int(item_id): tuple(tokenizer.encode(title, add_special_tokens=False)) + (eos,)
        for item_id, title in catalog[["item_id", "title"]].itertuples(index=False, name=None)
    }
    if (
        len(paths) != len(catalog)
        or len(set(paths.values())) != len(paths)
        or any(len(path) < 2 or len(path) > max_item_tokens or eos in path[:-1]
               for path in paths.values())
    ):
        raise ValueError(
            "Catalog items need unique IDs and nonempty, unique token paths "
            "without internal EOS and within max_item_tokens (including EOS)"
        )
    return paths


class RecommendationDataset(Dataset):
    """Read prepared examples and tokenize each history and target on access.

    Catalog token paths are shared by SFT, sampling and decoding. Context is
    shortened only by dropping whole oldest history items; targets retain EOS.
    An answer token budget reserves room for a sampled title as well.
    """

    def __init__(
        self, examples_path, catalog, tokenizer, *, item_tokens=None, item_groups=None,
        max_length=1024, max_item_tokens=128, max_examples=None, answer_token_budget=None,
    ):
        self.examples = list(islice(iter_jsonl(examples_path), max_examples))
        self.titles = catalog.set_index("item_id")["title"].to_dict()
        self.tokenizer = tokenizer
        self.item_groups = item_groups
        self.item_tokens = (
            encode_catalog(catalog, tokenizer, max_item_tokens=max_item_tokens)
            if item_tokens is None else item_tokens
        )
        self.max_length = max_length
        self.answer_token_budget = answer_token_budget

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        example = self.examples[index]
        history = [self.titles[item_id] for item_id in example["history_item_ids"]]
        answer = list(self.item_tokens[example["target_item_id"]])
        answer_budget = max(len(answer), self.answer_token_budget or 0)
        prompt_ids = encode_prompt(self.tokenizer, history)
        while len(prompt_ids) + answer_budget > self.max_length:
            if not history:
                raise ValueError("The empty-history prompt and reserved answer tokens exceed max_length")
            history = history[1:]
            prompt_ids = encode_prompt(self.tokenizer, history)
        return {
            "input_ids": prompt_ids + answer,
            "labels": [-100] * len(prompt_ids) + answer,
            "prompt_ids": prompt_ids,
        }


class RecommendationCollator:
    """Right-pad SFT sequences and separately left-pad generation prompts."""

    def __init__(self, tokenizer):
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = tokenizer.eos_token_id
        if self.pad_id is None:
            raise ValueError("The tokenizer must define a padding or EOS token")

    def __call__(self, examples):
        batch_size = len(examples)
        sequence_length = max(len(example["input_ids"]) for example in examples)
        prompt_length = max(len(example["prompt_ids"]) for example in examples)
        input_ids = torch.full((batch_size, sequence_length), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        labels = torch.full_like(input_ids, -100)
        prompt_input_ids = torch.full((batch_size, prompt_length), self.pad_id, dtype=torch.long)
        prompt_attention_mask = torch.zeros_like(prompt_input_ids)
        for row, example in enumerate(examples):
            length = len(example["input_ids"])
            input_ids[row, :length] = torch.tensor(example["input_ids"], dtype=torch.long)
            attention_mask[row, :length] = 1
            labels[row, :length] = torch.tensor(example["labels"], dtype=torch.long)
            if not example["prompt_ids"]:
                raise ValueError("Each sequence needs at least one prompt token")
            start = prompt_length - len(example["prompt_ids"])
            prompt_input_ids[row, start:] = torch.tensor(example["prompt_ids"], dtype=torch.long)
            prompt_attention_mask[row, start:] = 1
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "prompt_input_ids": prompt_input_ids,
            "prompt_attention_mask": prompt_attention_mask,
        }


class UpdateCollator:
    """Reduce padding within one shuffled update without moving examples between updates."""

    def __init__(self, collator, batch_size):
        self.collator = collator
        self.batch_size = batch_size

    def __call__(self, rows):
        rows = sorted(rows, key=lambda row: len(row["input_ids"]))
        return [self.collator(rows[i:i + self.batch_size]) for i in range(0, len(rows), self.batch_size)]
