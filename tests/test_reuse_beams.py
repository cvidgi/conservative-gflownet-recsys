import gzip
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import evaluate_h1_h2


@pytest.fixture
def saved_test(tmp_path, monkeypatch):
    root = tmp_path / "run"
    checkpoint = root / "best"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter_model.safetensors").write_bytes(b"weights")
    (checkpoint / "training_config.json").write_text(json.dumps({
        "loss": {"alpha_new": 0.0, "alpha_invalid": 0.0, "beta": 0.01},
    }))
    pd.DataFrame({
        "item_id": [21, 33, 45], "title": ["A", "B", "C"],
        "train_count": [12, 0, 6], "item_group": ["warm", "cold_test", "warm"],
    }).to_csv(tmp_path / "catalog.csv.gz", index=False)
    (tmp_path / "examples").mkdir()
    with gzip.open(tmp_path / "examples/test.jsonl.gz", "wt") as stream:
        for i, target in enumerate([21, 33, 45]):
            stream.write(json.dumps({"user_id": i, "target_item_id": target, "history_item_ids": [21]}) + "\n")

    tokenizer = SimpleNamespace(encode=lambda text, **kw: [ord(text[0])], eos_token_id=1, pad_token_id=0)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: tokenizer)
    model = SimpleNamespace(backbone=SimpleNamespace())
    monkeypatch.setattr("models.adapters.load_for_evaluation", lambda *a, **kw: SimpleNamespace(to=lambda d: model))
    monkeypatch.setattr("decoding.beam_recommend", lambda *a, **kw:
                        [[45, 33] if "trie" in kw else [None, 21] for _ in a[1]])
    calls = []

    def rank(*args, **kw):
        calls.append(args[4])
        return 2

    monkeypatch.setattr("decoding.catalog.catalog_rank_at_k", rank)

    def run(out, *options):
        monkeypatch.setattr(sys, "argv", ["evaluate_h1_h2.py", "--data-dir", str(tmp_path),
                                         "--output-dir", str(out), "--device", "cpu", *map(str, options)])
        evaluate_h1_h2.main()
        return json.loads((out / "summary.json").read_text())

    old = root / "test"
    run(old, "--checkpoint", checkpoint, "--split", "test", "--catalog-users", 0, "--ks", 1, 2,
        "--num-beams", 2, "--reserve-item-tokens", "--max-length", 80, "--max-item-tokens", 6,
        "--seed", 7, "--precision", "bfloat16")
    monkeypatch.setattr("decoding.beam_recommend", lambda *a, **kw: pytest.fail("Beam search repeated"))
    return run, old, checkpoint, calls


def test_reuse_lists_and_extend_catalog_subset(saved_test, tmp_path):
    run, old, checkpoint, calls = saved_test
    subset = tmp_path / "subset"
    result = run(subset, "--reuse-beams", old, "--catalog-users", 1, "--batch-size", 1)
    assert result["loss"] == {"alpha_new": 0.0, "alpha_invalid": 0.0, "beta": 0.01}
    assert result["arguments"]["checkpoint"] == str(checkpoint)
    assert result["arguments"]["precision"] == "bfloat16"
    assert result["counts"]["catalog_hr@2"] == len(calls) == 1
    assert calls[0] == [(65, 1), (67, 1), (66, 1)]
    full = tmp_path / "full"
    result = run(full, "--reuse-beams", subset, "--catalog-users", -1)
    assert result["counts"]["catalog_hr@2"] == len(calls) == 3
    assert result["means"]["catalog_hr@2"] == 1
    assert result["means"]["catalog_hr@1"] == 0
    original = pd.read_csv(old / "examples.csv")
    assert not any(col.startswith("catalog_") for col in original)
    pd.testing.assert_frame_equal(original, pd.read_csv(full / "examples.csv")[original.columns])
    assert (full / "catalog_tokens.csv.gz").is_file()


@pytest.mark.parametrize("legacy", [False, True])
def test_reuse_moved_run(saved_test, tmp_path, legacy):
    run, old, checkpoint, calls = saved_test
    if legacy:
        path = old / "summary.json"
        summary = json.loads(path.read_text())
        del summary["checkpoint_sha256"], summary["loss"]
        path.write_text(json.dumps(summary))
    moved = tmp_path / "relocated"
    old.parent.rename(moved)
    result = run(tmp_path / "out", "--reuse-beams", moved / old.name, "--checkpoint", moved / checkpoint.name,
                 "--catalog-users", -1)
    assert result["means"]["catalog_hr@2"] == 1
    assert result["checkpoint_sha256"]


@pytest.mark.parametrize("mismatch", [
    "prompts_sha256", "catalog_sha256", "checkpoint_sha256", "target_item_id", "example_index",
    "free_item_ids", "constrained_item_ids", "num_beams", "split", "checkpoint path", "tokenized catalog",
])
def test_reject_incompatible_beams_before_scoring(saved_test, tmp_path, capsys, mismatch):
    run, old, checkpoint, calls = saved_test
    options = []
    path = old / "summary.json"
    summary = json.loads(path.read_text())
    if mismatch in ("prompts_sha256", "catalog_sha256"):
        summary[mismatch] = "different"
    elif mismatch == "checkpoint_sha256":
        (checkpoint / "adapter_model.safetensors").write_bytes(b"changed")
    elif mismatch == "checkpoint path":
        del summary["checkpoint_sha256"]
        options = ["--checkpoint", tmp_path / "different" / "best"]
    elif mismatch == "tokenized catalog":
        tokens = pd.read_csv(old / "catalog_tokens.csv.gz")
        tokens.loc[0, "token_ids"] = "[55,1]"
        tokens.to_csv(old / "catalog_tokens.csv.gz", index=False)
    elif mismatch in ("num_beams", "split"):
        options = ["--" + mismatch.replace("_", "-"), "3" if mismatch == "num_beams" else "validation"]
    else:
        frame = pd.read_csv(old / "examples.csv")
        if mismatch == "free_item_ids":
            del frame[mismatch]
        else:
            frame.loc[0, mismatch] = "[0,45]" if mismatch == "constrained_item_ids" else 999
        frame.to_csv(old / "examples.csv", index=False)
    path.write_text(json.dumps(summary))
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        run(out, "--reuse-beams", old, *options)
    assert "Cannot reuse test" in capsys.readouterr().err
    assert not out.exists() and not calls
