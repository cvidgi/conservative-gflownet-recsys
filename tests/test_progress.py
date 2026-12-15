"""Terminal progress must count optimizer updates and preserve machine-readable logs."""

import io
import json
from pathlib import Path
import sys

import pytest
from transformers import Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import SFTRecommender
from training import TrainConfig, train_model


class Tokenizer:
    pad_token_id, eos_token_id = 0, 1

    def save_pretrained(self, path):
        pass


class Rows(list):
    item_tokens = {i: (i, 1) for i in range(3, 13)}
    examples = [{"target_item_id": i} for i in range(3, 6)]


def run_training(tmp_path, monkeypatch, *, tty, **options):
    stream = io.StringIO()
    stream.isatty = lambda: tty
    monkeypatch.setattr(sys, "stderr", stream)
    model = SFTRecommender(Qwen2ForCausalLM(Qwen2Config(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, pad_token_id=0, eos_token_id=1,
    )))
    rows = Rows(dict(prompt_ids=[2], input_ids=[2, i, 1], labels=[-100, i, 1]) for i in range(3, 6))
    config = TrainConfig(epochs=2, device="cpu", batch_size=1, gradient_accumulation_steps=2,
                         save_best_only=True, **options)
    train_model(model, Tokenizer(), rows, rows, output_dir=tmp_path / "run", config=config)
    return stream.getvalue()


def test_terminal_progress_counts_updates_and_caps_last_epoch(tmp_path, monkeypatch):
    output = run_training(tmp_path, monkeypatch, tty=True, max_steps=3, selection_metric="ndcg@10")
    # Three rows per epoch give two updates, then max_steps allows just one more.
    assert any("Epoch 1/2" in line and "2/2" in line for line in output.splitlines())
    assert any("Epoch 2/2" in line and "1/1" in line for line in output.splitlines())
    assert "sft=" in output
    assert "Validation CE" in output and "Validation NDCG@10" in output
    logs = (tmp_path / "run/steps.jsonl").read_text().splitlines()
    assert [json.loads(line)["step"] for line in logs] == [1, 2, 3]


@pytest.mark.parametrize("tty,options", [(False, {}), (True, {"benchmark_steps": 1, "benchmark_warmup": 1})])
def test_no_bars_in_redirected_output_or_benchmarks(tmp_path, monkeypatch, tty, options):
    output = run_training(tmp_path, monkeypatch, tty=tty, **options)
    assert "\r" not in output and "Epoch 1/" not in output and "Validation CE" not in output
