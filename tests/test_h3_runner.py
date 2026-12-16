import hashlib
import json
from pathlib import Path
import sys

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import LLMRecommender
from scripts.run_h3 import commands, main, parse_args, run_dir
from training.flow_batch import FlowBatchBuilder
from training.trainer import TrainConfig, _adam_offload_parameters, _move_adam_moments, train_model


def option(cmd, key):
    return cmd[cmd.index(key) + 1]


def test_flower_preserves_h3_training_options_and_keeps_zero_separate(tmp_path):
    flags = ["--output-dir", str(tmp_path), "--train-only", "--model-name", "Qwen/Qwen2.5-0.5B-Instruct",
             "--beta", "0.01", "--fast", "--compile", "--max-length", "352", "--batch-size", "16",
             "--gradient-accumulation-steps", "2", "--bucket-window", "256", "--epochs", "3"]
    flower, = commands(parse_args([*flags, "--flower"]))
    zero, cflower = commands(parse_args([*flags, "--alphas", "0", "1"]))
    assert option(flower, "--variant") == "flower"
    assert option(flower, "--output-dir") == tmp_path / "seed_42/flower"
    assert "--alpha-new" not in flower and "--alpha-invalid" not in flower
    assert option(zero, "--output-dir") == tmp_path / "seed_42/invalid_1/new_0"
    assert option(zero, "--variant") == "two-level"
    assert option(zero, "--alpha-invalid") == 1 and option(zero, "--alpha-new") == 0
    assert option(cflower, "--variant") == "cflower"

    def recipe(command):
        args = list(command)
        for flag in ("--variant", "--output-dir", "--alpha-invalid", "--alpha-new"):
            if flag in args:
                pos = args.index(flag)
                del args[pos:pos + 2]
        return args

    assert recipe(flower) == recipe(cflower) == recipe(zero)


@pytest.mark.parametrize("variant", [["--flower"], ["--alphas", "1"]])
@pytest.mark.parametrize("users", [-1, 0, 100])
def test_final_catalog_ranking_is_evaluation_only(variant, users):
    args = parse_args([*variant, "--catalog-users", str(users), "--split", "test"])
    train, evaluate = commands(args)
    assert "--catalog-users" not in train
    assert option(evaluate, "--catalog-users") == users
    assert option(evaluate, "--checkpoint") == option(train, "--output-dir") / "best"
    assert option(evaluate, "--output-dir") == option(train, "--output-dir") / "test"


@pytest.mark.parametrize("flags", [[], ["--flower", "--alphas", "0"], ["--flower", "--alpha-new", "0"],
                                   ["--alphas", "0", "--alpha-invalid", "0"], ["--flower", "--catalog-users", "-2"]])
def test_reject_invalid_variants_or_catalog_users(flags):
    with pytest.raises(SystemExit):
        parse_args(flags)


def test_flower_eval_only_checks_existing_checkpoint(tmp_path, monkeypatch):
    data = tmp_path / "data"
    (data / "examples").mkdir(parents=True)
    (data / "examples/test.jsonl.gz").touch()
    (data / "catalog.csv.gz").write_bytes(b"catalog")
    out = tmp_path / "seed_43/flower"
    (out / "best").mkdir(parents=True)
    (out / "best/config.json").touch()
    metadata = {"catalog_sha256": hashlib.sha256(b"catalog").hexdigest(), "variant": "flower"}
    (out / "data_config.json").write_text(json.dumps(metadata))
    monkeypatch.setattr(sys, "argv", ["run_h3.py", "--flower", "--eval-only", "--split", "test", "--seed", "43",
                                    "--output-dir", str(tmp_path), "--data-dir", str(data), "--catalog-users", "-1"])
    calls = []
    monkeypatch.setattr("scripts.run_h3.subprocess.run", lambda argv, check: calls.append(argv))
    main()
    evaluation, = calls
    assert Path(evaluation[1]).name == "evaluate_h1_h2.py"
    assert option(evaluation, "--checkpoint") == str(out / "best")
    assert option(evaluation, "--catalog-users") == "-1"
    metadata["variant"] = "two-level"
    (out / "data_config.json").write_text(json.dumps(metadata))
    with pytest.raises(SystemExit, match="Expected a Flower checkpoint"):
        main()
    assert len(calls) == 1


def test_h3_runs_only_requested_alphas_in_order(tmp_path):
    args = parse_args(["--output-dir", str(tmp_path), "--alpha-invalid", "2", "--alphas", "0.3", "2", "0"])
    plan = list(commands(args))
    trains = [cmd for cmd in plan if cmd[1].name == "train_recommender.py"]
    assert [option(t, "--variant") for t in trains] == ["two-level", "cflower", "two-level"]
    assert [option(t, "--alpha-new") for t in trains if "--alpha-new" in t] == [0.3, 0.]
    assert len({option(t, "--output-dir") for t in trains}) == 3
    for t in trains:
        assert option(t, "--alpha-invalid") == 2
        assert option(t, "--precision") == "full-bf16"
        assert option(t, "--batch-size") == 1
        assert option(t, "--gradient-accumulation-steps") == 16
        assert "--gradient-checkpointing" in t
    comparisons = [c for c in plan if c[1].name == "compare_h3.py"]
    assert len(comparisons) == 2
    assert all(option(c, "--baseline") == option(trains[1], "--output-dir") / "validation" for c in comparisons)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("precision,training", [("bf16", "full-bf16"), ("float32", "float32"),
                                               ("amp-bf16", "bfloat16"), ("fp16", "float16")])
def test_single_alpha_no_implicit_baseline(precision, training):
    plan = list(commands(parse_args(["--alphas", "0.1", "--precision", precision, "--no-gradient-checkpointing"])))
    assert len(plan) == 2
    train, evaluate = plan
    assert option(train, "--precision") == training
    assert "--gradient-checkpointing" not in train
    assert option(evaluate, "--precision") == ("bfloat16" if training == "full-bf16" else "float32")
    assert option(evaluate, "--catalog-users") == 0


@pytest.mark.parametrize("values", [["-0.1"], ["1.1"], ["nan"], ["0", "0.0"], ["inf"]])
def test_bad_alpha_rejected_before_launch(values):
    with pytest.raises(SystemExit):
        parse_args(["--alphas", *values])


def test_offload_option_is_training_only():
    plan = list(commands(parse_args(["--alphas", "1", "0.1", "--offload-adam-gib", "2"])))
    for cmd in plan:
        if cmd[1].name == "train_recommender.py":
            assert option(cmd, "--offload-adam-gib") == 2
        else:
            assert "--offload-adam-gib" not in cmd
    for value in ("-1", "nan", "inf"):
        with pytest.raises(SystemExit):
            parse_args(["--alphas", "0.1", "--offload-adam-gib", value])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="needs CUDA BF16"))])
def test_adam_offload_keeps_updates_and_step_counter(device):
    params = [torch.nn.Parameter(torch.ones(n, device=device, dtype=torch.bfloat16)) for n in (3, 32, 8)]
    ref = [torch.nn.Parameter(p.detach().clone()) for p in params]
    opt = torch.optim.AdamW(params, fused=True, foreach=False, lr=0.01)
    control = torch.optim.AdamW(ref, fused=True, foreach=False, lr=0.01)
    assert _adam_offload_parameters(params, 0) == []
    selected = _adam_offload_parameters(params, 130 / 2**30)
    assert [p.numel() for p in selected] == [32, 8]
    assert _move_adam_moments(opt, selected, to_cpu=False) == 0
    assert not opt.state
    for step in range(3):
        for p, r in zip(params, ref):
            r.grad = torch.full_like(r, step + 1.)
            p.grad = r.grad.clone()
        _move_adam_moments(opt, selected, to_cpu=False)
        opt.step()
        control.step()
        assert _move_adam_moments(opt, selected, to_cpu=True) == 160
        for i, (p, r) in enumerate(zip(params, ref)):
            assert torch.equal(p, r)
            assert opt.state[p]["step"].device == p.device
            assert opt.state[p]["step"].item() == step + 1
            for key in ("exp_avg", "exp_avg_sq"):
                moment = opt.state[p][key]
                assert moment.device.type == ("cpu" if i else device)
                assert moment.dtype == p.dtype
                assert torch.equal(moment.cpu(), control.state[r][key].cpu())


def test_eval_only_guards_against_mixing_holdout_and_natural(tmp_path, monkeypatch):
    root = tmp_path / "out"
    data = tmp_path / "data"
    (data / "examples").mkdir(parents=True)
    (data / "examples/test.jsonl.gz").touch()
    (data / "catalog.csv.gz").write_bytes(b"other catalog")
    args = ["--alphas", "0.5", "--eval-only", "--split", "test",
            "--output-dir", str(root), "--data-dir", str(data)]
    run = run_dir(parse_args(args), 0.5)
    (run / "best").mkdir(parents=True)
    (run / "best/config.json").write_text("{}")
    (run / "data_config.json").write_text(json.dumps({"catalog_sha256": "mismatch"}))
    monkeypatch.setattr(sys, "argv", ["run_h3.py", *args])
    with pytest.raises(SystemExit, match="Catalog differs"):
        main()
    assert not (run / "test").exists()


@pytest.mark.parametrize("precision,dtype", [("full-bf16", torch.bfloat16), ("float32", torch.float32)])
def test_two_full_updates_with_checkpointing(tmp_path, precision, dtype):
    class Tokenizer:
        pad_token_id, eos_token_id = 0, 1

        def save_pretrained(self, path):
            pass

    tokenizer = Tokenizer()
    torch.manual_seed(7)
    model = LLMRecommender(Qwen2ForCausalLM(Qwen2Config(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=32,
        eos_token_id=1, pad_token_id=0,
    )))
    builder = FlowBatchBuilder(tokenizer, {0: (2, 1), 1: (3, 1)}, {0: 1, 1: 0})
    row = {"input_ids": [5, 6, 2, 1], "labels": [-100, -100, 2, 1], "prompt_ids": [5, 6]}
    cfg = TrainConfig(epochs=1, batch_size=1, gradient_accumulation_steps=16, gradient_checkpointing=True,
                      device="cpu", precision=precision, learning_rate=1e-3)
    out = tmp_path / "run"
    initial = model.backbone.get_output_embeddings().weight.detach().to(dtype).clone()
    history = train_model(model, tokenizer, [row] * 32, [row], output_dir=out,
                          config=cfg, flow_batch_builder=builder)
    assert history[0]["global_step"] == 2
    assert model.backbone.is_gradient_checkpointing
    assert all(p.dtype == dtype and p.requires_grad for p in model.parameters())
    assert not torch.equal(initial, model.backbone.get_output_embeddings().weight)
    saved = torch.load(out / "best/training_state.pt", weights_only=True, map_location="cpu")
    moments = saved["optimizer"]["state"]
    assert moments and all(m["exp_avg"].dtype == m["exp_avg_sq"].dtype == dtype for m in moments.values())
    assert [json.loads(line)["step"] for line in (out / "steps.jsonl").read_text().splitlines()] == [1, 2]
