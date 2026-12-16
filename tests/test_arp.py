import gzip
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics import arp_metrics
from scripts import compare_h1_h2, evaluate_h1_h2


def test_arp_keeps_positions_and_includes_cold_items():
    scores = arp_metrics([None, 42, 3, 8], {42: 12, 3: 0, 8: 60}, [3, 1, 2])
    assert scores["arp@1"] == 0
    assert math.isnan(scores["arp_valid@1"])
    assert scores["arp@2"] == 6 and scores["arp_valid@2"] == 12
    assert scores["arp@3"] == 4 and scores["arp_valid@3"] == 6


@pytest.mark.parametrize("catalog_arp", [False, True])
def test_evaluation_records_popularity_and_full_test_catalog(tmp_path, monkeypatch, catalog_arp):
    catalog = pd.DataFrame({
        "item_id": [21, 33, 45, 80], "title": ["A", "B", "C", "D"],
        "train_count": [12, 0, 6, 4], "item_group": ["warm", "cold_test", "warm", "warm"],
    })
    catalog.to_csv(tmp_path / "catalog.csv.gz", index=False)
    (tmp_path / "examples").mkdir()
    with gzip.open(tmp_path / "examples/test.jsonl.gz", "wt") as stream:
        for i, target in enumerate([21, 33]):
            stream.write(json.dumps({"user_id": i, "target_item_id": target, "history_item_ids": []}) + "\n")

    tokenizer = SimpleNamespace(encode=lambda text, **kw: [ord(text[0])], eos_token_id=1, pad_token_id=0)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: tokenizer)
    model = SimpleNamespace(backbone=SimpleNamespace())
    monkeypatch.setattr("models.adapters.load_for_evaluation", lambda *a, **kw: SimpleNamespace(to=lambda d: model))
    monkeypatch.setattr("decoding.beam_recommend", lambda *a, **kw:
                        [[45, 33], [21, 45]] if "trie" in kw else [[None, 21], [None, None]])
    if catalog_arp:
        monkeypatch.setattr("decoding.score_catalog", lambda *a, **kw: torch.tensor([1., 3., 1., 0.]))
    else:
        monkeypatch.setattr("decoding.catalog.catalog_rank_at_k", lambda *a, **kw: 1)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["evaluate_h1_h2.py", "--data-dir", str(tmp_path), "--device", "cpu",
                                     "--split", "test", "--ks", "1", "2", "--catalog-users", "1",
                                     "--output-dir", str(out)])
    if catalog_arp:
        sys.argv.append("--catalog-arp")
    evaluate_h1_h2.main()

    frame = pd.read_csv(out / "examples.csv")
    assert json.loads(frame.free_item_ids[0]) == [None, 21]
    assert frame["free_arp@2"].tolist() == [6., 0.]
    assert frame["constrained_arp@2"].tolist() == [3., 9.]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["counts"]["free_arp_valid@1"] == 0
    assert "free_arp_valid@1" not in summary["means"]
    assert summary["means"]["free_arp_valid@2"] == 12
    assert summary["means"]["free_arp@2"] == 3
    assert summary["counts"]["catalog_hr@2"] == 1
    if catalog_arp:
        assert json.loads(frame.catalog_item_ids.dropna().item()) == [33, 21]
        assert frame["catalog_arp@2"].dropna().item() == 6
        assert summary["counts"]["catalog_arp@2"] == 1
    else:
        assert "catalog_arp@2" not in frame and "catalog_item_ids" not in frame
    assert summary["slices"]["cold_test"]["means"]["constrained_arp@2"] == 9
    tokens = pd.read_csv(out / "catalog_tokens.csv.gz")
    assert tokens.item_id.tolist() == catalog.item_id.tolist()
    assert tokens.train_count.tolist() == [12, 0, 6, 4]
    assert tokens.token_ids.map(json.loads).tolist() == [[ord(c), 1] for c in "ABCD"]


@pytest.mark.parametrize("legacy", [False, True])
def test_compare_pairs_arp_only_when_available(tmp_path, monkeypatch, capsys, legacy):
    for i, name in enumerate(["flower", "cflower"]):
        run = tmp_path / name
        run.mkdir()
        frame = pd.DataFrame({"example_index": [1, 2], "user_id": [5, 6], "target_item_id": [8, 9]})
        for mode in ("free", "constrained"):
            frame[f"{mode}_hr@5"] = [0., 1.]
            if not (legacy and i):
                frame[f"{mode}_arp@5"] = [2 + i, 0.]
                frame[f"{mode}_arp_valid@5"] = [5 + i, None if i else 1.]
        frame.to_csv(run / "examples.csv", index=False)
        (run / "summary.json").write_text('{"invalid_rate": {}}')
    monkeypatch.setattr(sys, "argv", ["compare_h1_h2.py", "--subtb", str(tmp_path / "flower"),
                                     "--csubtb", str(tmp_path / "cflower"), "--samples", "10"])
    compare_h1_h2.main()
    results = json.loads(capsys.readouterr().out)["metrics"]
    assert "D" in results["hr@5"]
    if legacy:
        assert "arp@5" not in results
    else:
        assert results["arp@5"]["delta_free"]["mean"] == .5
        assert "explained_by_validity" not in results["arp@5"]
        valid = results["arp_valid@5"]["delta_free"]
        assert valid["examples"] == 1 and valid["mean"] == 1


def test_missing_valid_lists_across_seeds_do_not_affect_ranking(tmp_path):
    def run(name, valid):
        path = tmp_path / name
        path.mkdir()
        (path / "summary.json").write_text('{"invalid_rate": {}}')
        pd.DataFrame({
            "example_index": [1], "user_id": [3], "target_item_id": [7],
            "free_ndcg@10": [0.], "constrained_ndcg@10": [1.],
            "free_arp_valid@10": [valid], "constrained_arp_valid@10": [10.],
        }).to_csv(path / "examples.csv", index=False)
        return path

    plain = [run("a", 3.), run("b", None)]
    penalized = [run("c", 1.), run("d", 2.)]
    report = compare_h1_h2.compare(plain, penalized, [42, 43], samples=5)
    json.dumps(report, allow_nan=False)
    assert report["scores"]["subtb"]["free_arp_valid@10"] == {"mean": 3., "std": None}
    assert "delta_free" not in report["metrics"]["arp_valid@10"]
    assert report["metrics"]["arp_valid@10"]["delta_constrained"]["examples"] == 1
    assert report["metrics"]["ndcg@10"]["delta_free"]["mean"] == 0.
