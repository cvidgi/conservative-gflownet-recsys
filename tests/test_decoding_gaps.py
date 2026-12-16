"""Saved test results suffice for all diagnostics except missing catalog ranks."""

import json
import math
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.decoding_gaps import markdown
from metrics import list_rank, rank_metrics
from scripts.check_penalties import variant
from scripts.compare_h1_h2 import compare


def runs(tmp_path, *, masks=((1, 2), (1, 2)), lists=True):
    paths = []
    for i, name in enumerate(("flower", "cflower")):
        path = tmp_path / name / "test"
        path.mkdir(parents=True)
        paths.append(path)
        # User 1 has two prompts. User 3 never has an exact rank in the default pair.
        rows = []
        for j, user in enumerate([1, 1, 2, 3]):
            row = dict(example_index=j, user_id=user, target_item_id=42)
            free = [42, 9] if i else [None, 42]
            if user == 3:
                free = [None, 5] if i else [42, 10]
            constrained = [42, 5] if i else [4, 6]
            for mode, items in (("free", free), ("constrained", constrained)):
                row[mode + "_invalid"] = items.count(None)
                if lists:
                    row[mode + "_item_ids"] = json.dumps(items)
                metrics = rank_metrics(list_rank(items, 42), [1, 2])
                row.update({mode + "_" + key: value for key, value in metrics.items()})
            if user in masks[i]:
                rank = 1 if i and user == 1 else None
                row.update({"catalog_" + key: val for key, val in rank_metrics(rank, [1, 2]).items()})
            rows.append(row)
        frame = pd.DataFrame(rows[::1 if i else -1])
        frame.to_csv(path / "examples.csv", index=False)
        summary = {
            "loss": {"alpha_invalid": i, "alpha_new": i, "beta": .01},
            "examples": len(rows), "invalid_rate": {"free": frame.free_invalid.mean() / 2, "constrained": 0.},
            "catalog_sha256": "a", "prompts_sha256": "b", "arguments": {"num_beams": "2", "split": "test"},
        }
        (path / "summary.json").write_text(json.dumps(summary))
    return paths


def analyze(paths):
    result = compare([paths[0]], [paths[1]], [42], samples=50)
    json.dumps(result, allow_nan=False)
    return result


def test_matched_catalog_recomputes_all_effects_on_same_users(tmp_path):
    result = analyze(runs(tmp_path, masks=((1, 2), (1, 2, 3))))
    assert result["penalties_verified"]
    assert result["catalog_subset"]["users"] == 2 and result["catalog_subset"]["examples"] == 3
    assert result["invalid_rate_change"]["free"]["delta"]["mean"] == -.25
    assert result["catalog_subset"]["invalid_rate_change"]["free"]["delta"]["mean"] == -.5
    gap = result["metrics"]["ndcg@2"]
    matched = gap["matched_catalog"]
    assert gap["delta_free"]["mean"] != matched["delta_free"]["mean"]
    assert matched["delta_free"]["mean"] == pytest.approx(1 - 1 / math.log2(3))
    assert matched["delta_constrained"]["mean"] == 1
    assert matched["delta_catalog"]["mean"] == pytest.approx(2/3)
    assert matched["constrained_minus_catalog"]["mean"] == pytest.approx(1/3)
    assert matched["free_minus_compact"]["mean"] == pytest.approx(1 - 1 / math.log2(3))
    assert matched["compact_minus_constrained"]["mean"] == -1
    keys = ("free_minus_compact", "compact_minus_constrained", "constrained_minus_catalog", "delta_catalog")
    assert sum(matched[key]["mean"] for key in keys) == pytest.approx(matched["delta_free"]["mean"])
    assert "explained_by_validity" not in gap
    assert "Число примеров — 3, пользователей — 2" in markdown(result)


def test_same_user_bootstrap_and_no_replenishment(tmp_path):
    result = analyze(runs(tmp_path, masks=((1, 2, 3), (1, 2, 3))))
    for k in (1, 2):
        hr = result["metrics"][f"hr@{k}"]
        assert hr["free_minus_compact"] == dict(mean=0., low=0., high=0.)
    assert result["metrics"]["ndcg@1"]["free_minus_compact"]["mean"] == 0
    assert result["metrics"]["ndcg@2"]["constrained_minus_catalog"]["mean"] == .5
    assert result["metrics"]["ndcg@2"]["matched_catalog"]["D"] == result["metrics"]["ndcg@2"]["D"]


@pytest.mark.parametrize("masks", [((), ()), ((), (1, 2)), ((1,), (2,))])
def test_no_matched_exact_rank_still_reports_search_and_validity(tmp_path, masks):
    result = analyze(runs(tmp_path, masks=masks, lists=False))
    score = result["metrics"]["ndcg@2"]
    assert "D" in score and "delta_catalog" not in score and "delta_compact" not in score
    assert result["catalog_subset"]["users"] == 0
    assert "Точный ранг отсутствует" in markdown(result)


def test_one_exact_user_no_spurious_interval(tmp_path):
    result = analyze(runs(tmp_path, masks=((1, 2), (1, 3))))
    assert result["catalog_subset"]["users"] == 1
    assert result["metrics"]["hr@1"]["matched_catalog"]["D"]["low"] is None
    assert "нет ДИ" in markdown(result)


def test_check_legacy_penalties_and_reject_new_zero(tmp_path):
    paths = runs(tmp_path)
    path = paths[0] / "summary.json"
    summary = json.loads(path.read_text())
    loss = summary.pop("loss")
    summary["arguments"]["checkpoint"] = "old_machine/flower/best"
    path.write_text(json.dumps(summary))
    assert not analyze(paths)["penalties_verified"]
    best = paths[0].parent / "best"
    best.mkdir()
    loss["alpha_invalid"] = 1
    (best / "training_config.json").write_text(json.dumps({"loss": loss}))
    with pytest.raises(ValueError, match="expected Flower, found two-level"):
        analyze(paths)
    assert variant(dict(alpha_new=0, alpha_invalid=0, beta=0)) == "SFT"


@pytest.mark.parametrize("error", ["loss", "beta", "num_beams", "split", "rows", "catalog", "free"])
def test_reject_incomparable_or_corrupt_evaluations(tmp_path, error):
    paths = runs(tmp_path)
    path = paths[1] / "summary.json"
    summary = json.loads(path.read_text())
    if error == "loss":
        summary["loss"]["alpha_new"] = 0
    elif error == "beta":
        summary["loss"]["beta"] = 1
    elif error in ("num_beams", "split"):
        summary["arguments"][error] = "different"
    elif error == "rows":
        summary["examples"] += 1
    else:
        csv = paths[1] / "examples.csv"
        frame = pd.read_csv(csv)
        frame.loc[0, error + "_ndcg@2"] = None
        frame.to_csv(csv, index=False)
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError):
        analyze(paths)
