"""Verify the optimized training graph against independent SFT and Flow passes."""

import json
from pathlib import Path
import sys

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets.language_model import RecommendationCollator
from models import LLMRecommender
from scripts.run_h3 import benchmark_trials, commands, parse_args, run_dir, sweep
from training.flow_batch import FlowBatchBuilder
from training.trainer import TrainConfig, train_model


class Tokenizer:
    pad_token_id, eos_token_id = 0, 1

    def save_pretrained(self, path):
        pass


def small_model(**kwargs):
    torch.manual_seed(42)
    config = Qwen2Config(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        eos_token_id=1, pad_token_id=0, tie_word_embeddings=True,
    )
    return LLMRecommender(Qwen2ForCausalLM(config), **kwargs)


def builder():
    return FlowBatchBuilder(Tokenizer(), {1: (4, 5, 6, 1), 2: (7, 1), 3: (4, 8, 1), 4: (3, 1)},
                            {1: 1, 2: 2, 3: 0, 4: 0}, fast_sampler=True)


def rows():
    return [dict(input_ids=p+a, prompt_ids=p, labels=[-100]*len(p)+a)
            for p, a in [([9, 10, 11], [4, 5, 6, 1]), ([8], [7, 1]), ([11, 12, 13, 14], [7, 1])]]


@pytest.mark.parametrize("invalid,new", [(1., 0.1), (1., 1.), (1., 0.), (0., 0.), (0., 0.1)])
def test_shared_prompt_and_compact_logits_match_full_gradients(invalid, new):
    model = small_model(alpha_invalid=invalid, alpha_new=new)
    batch = RecommendationCollator(Tokenizer())(rows())
    paths = [(7, 1), (4, 5, 6, 1), (4, 5, 6, 1)]
    model.configure_training(share_prompt=True)
    flow = builder()(model, batch, paths=paths)
    for i, row in enumerate(rows()):
        assert flow.input_ids[i][flow.attention_mask[i].bool()].tolist() == row["prompt_ids"] + list(paths[i])
    args = (batch["input_ids"], batch["attention_mask"], batch["labels"], flow)
    ref = model(*args)
    ref["loss"].backward()
    grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    counts = []
    model.backbone.lm_head.register_forward_pre_hook(lambda module, args: counts.append(args[0].size(0)))
    got = model(*args, loss_only=True)
    assert counts == [int((batch["labels"] != -100).sum()) + sum(map(len, paths))]
    for key in ("loss", "flow_loss", "sft_loss"):
        torch.testing.assert_close(got[key], ref[key])
    got["loss"].backward()
    for param, grad in zip(model.parameters(), grads):
        torch.testing.assert_close(param.grad, grad, atol=2e-5, rtol=2e-4)
    with torch.no_grad():
        validation = model.eval()(*args[:3], loss_only=True)
        torch.testing.assert_close(validation["loss"], ref["sft_loss"])


def test_fast_cli_can_override_defaults_and_benchmark_does_not_evaluate():
    args = parse_args(["--alphas", "0.1", "--fast", "--compile", "--lora-rank", "4",
                       "--lora-targets", "q_proj", "k_proj", "--benchmark-steps", "5"])
    train, = commands(args)
    assert all(x in train for x in ("--lora", "--compile", "--fast-sampler", "--share-prompt", "k_proj"))
    assert "--gradient-checkpointing" not in train
    assert train[train.index("--lora-rank") + 1] == 4
    assert args.batch_size == args.gradient_accumulation_steps == 4
    args = parse_args(["--alphas", "0", "--fast", "--no-share-prompt", "--no-fast-sampler",
                       "--gradient-checkpointing", "--batch-size", "8", "--gradient-accumulation-steps", "2"])
    train, evaluate = commands(args)
    assert args.batch_size == 8 and args.gradient_accumulation_steps == 2
    assert "--gradient-checkpointing" in train
    assert "--share-prompt" not in train and "--fast-sampler" not in train
    assert "--lora" not in evaluate
    for invalid in (["--lora-rank", "0"], ["--benchmark-steps", "0"], ["--lora-dropout", "nan"],
                    ["--benchmark-steps", "2", "--max-steps", "3"], ["--benchmark-steps", "2", "--eval-only"]):
        with pytest.raises(SystemExit):
            parse_args(["--alphas", "1", *invalid])


@pytest.mark.parametrize("benchmark", [False, True])
def test_full_fast_update_with_partial_group_and_lora(tmp_path, benchmark):
    pytest.importorskip("peft")
    base = tmp_path / "base"
    small_model().backbone.save_pretrained(base)
    model = LLMRecommender.from_pretrained(str(base), local_files_only=True)
    cfg = TrainConfig(
        epochs=1, device="cpu", batch_size=2, gradient_accumulation_steps=2, learning_rate=0.01,
        fast_sampler=True, share_prompt=True, gradient_checkpointing=True, save_best_only=True,
        lora=True, compile_backend="eager", benchmark_steps=1 if benchmark else None, benchmark_warmup=1,
    )
    out = tmp_path / "trial"
    data = rows() * 2 + rows()[:1]
    flow = builder()
    calls = []
    sample = flow._sample_paths

    def track(model, prompts, mask):
        calls.append(len(prompts))
        return sample(model, prompts, mask)

    flow._sample_paths = track
    history = train_model(model, Tokenizer(), data, rows(), output_dir=out, config=cfg, flow_batch_builder=flow)
    assert calls == [4, 3]
    assert any(p.detach().abs().sum() > 0 for name, p in model.named_parameters() if "lora_B" in name)
    if benchmark:
        report = json.loads((out / "profile.json").read_text())
        assert report["steps"] == 1 and report["examples"] == 3 and report["mean_step_seconds"] > 0
        assert set(report["stage_ms_per_step"]) == {
            "data", "sampling", "forward_loss", "flow_batch", "backward", "optimizer",
        }
        assert not (out / "best").exists() and not history
    else:
        assert history[0]["global_step"] == 2
        assert (out / "best/adapter_model.safetensors").exists()
        assert not (out / "best/model.safetensors").exists()
        assert not (out / "profile.json").exists()


def test_sweep_keeps_effective_batch_and_skips_failed_trials(tmp_path, monkeypatch):
    import subprocess

    args = parse_args(["--alphas", "0.1", "--fast", "--compile", "--benchmark-steps", "2",
                       "--sweep-batches", "2", "8", "--output-dir", str(tmp_path)])
    tried = []

    def run(trial):
        assert trial.batch_size * trial.gradient_accumulation_steps == 16
        tried.append((trial.batch_size, trial.compile))
        if trial.batch_size == 8 and trial.compile:
            raise subprocess.CalledProcessError(1, ["train"])
        out = run_dir(trial, .1)
        out.mkdir(parents=True)
        (out / "profile.json").write_text(json.dumps({
            "examples_per_second": trial.batch_size, "mean_step_seconds": 16 / trial.batch_size,
            "stage_percent": {"backward": 100.},
        }))

    monkeypatch.setattr("scripts.run_h3.run", run)
    sweep(args)
    assert tried == [(2, False), (2, True), (8, False), (8, True)]
    results = json.loads((tmp_path / "benchmark.json").read_text())
    assert len(results) == 3 and results[0]["batch_size"] == 8
    with pytest.raises(SystemExit):
        parse_args(["--alphas", "0.1", "--benchmark-steps", "2", "--sweep-batches", "3"])


def test_one_epoch_skips_redundant_beam_search_only_with_final_validation():
    args = ["--alphas", "0.1", "--epochs", "1"]
    train, evaluate = commands(parse_args(args))
    assert train[train.index("--selection-metric") + 1] == "ce"
    assert evaluate[evaluate.index("--split") + 1] == "validation"
    for extra in (["--selection-metric", "ndcg@10"], ["--train-only"], ["--split", "test"]):
        assert parse_args(args + extra).selection_metric == "ndcg@10"
    assert parse_args(["--alphas", "0.1", "--epochs", "3"]).selection_metric == "ndcg@10"


def test_sampler_and_accumulation_trial_options():
    flags = ["--alphas", "0.1", "--fast", "--compile", "--batch-size", "8",
             "--gradient-accumulation-steps", "2", "--lora-last-layers", "8", "--benchmark-steps", "2"]
    trials = list(benchmark_trials(parse_args(flags + ["--sweep-samplers"])))
    assert [(t.bucket_window, t.device_trie, t.cuda_graphs) for _, t in trials] == [
        (0, False, False), (256, False, False), (256, True, False), (256, True, True)]
    for _, trial in trials:
        cmd, = commands(trial)
        assert "--compile" in cmd and cmd[cmd.index("--lora-last-layers")+1] == 8
        assert ("--cuda-graphs" in cmd) == trial.cuda_graphs
        assert ("--device-trie" in cmd) == trial.device_trie
        assert ("--bucket-window" in cmd) == bool(trial.bucket_window)
    trials = list(benchmark_trials(parse_args(flags + ["--sweep-accumulations", "2", "4", "8"])))
    assert [t.batch_size*t.gradient_accumulation_steps for _, t in trials] == [16, 32, 64]
    assert parse_args(flags + ["--cuda-graphs"]).device_trie
    for extra in (["--bucket-window", "8"], ["--sweep-accumulations", "2", "0"],
                  ["--sweep-samplers", "--device-trie"], ["--device", "cpu", "--cuda-graphs"]):
        with pytest.raises(SystemExit):
            parse_args(flags + extra)


def test_accumulation_sweep_ranks_throughput_not_step_time(tmp_path, monkeypatch):
    args = parse_args(["--alphas", "1", "--fast", "--benchmark-steps", "2",
                       "--sweep-accumulations", "2", "4", "--output-dir", str(tmp_path)])

    def run(trial):
        out = run_dir(trial, 1.0)
        out.mkdir(parents=True)
        count = trial.gradient_accumulation_steps
        (out / "profile.json").write_text(json.dumps({
            "examples_per_second": count * 4 / (count+1), "mean_step_seconds": count+1, "stage_percent": {},
        }))

    monkeypatch.setattr("scripts.run_h3.run", run)
    sweep(args)
    assert json.loads((tmp_path / "benchmark.json").read_text())[0]["accumulation"] == 4
