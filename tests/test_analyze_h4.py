"""H4 uses only the saved test artifacts and runs without a language model."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.h4_stats import FEATURES, analyze_groups, quantile_groups
from scripts.analyze_h4 import load_pair, parse_args, run


@pytest.fixture
def pair(tmp_path):
    catalog = pd.DataFrame({
        "item_id": [1, 2, 3, 4], "train_count": [5] * 4, "item_group": ["warm"] * 4,
        "token_ids": ["[10,99]", "[20,99]", "[30,40,99]", "[30,41,99]"],
    })
    summary = {"catalog_sha256": "abc", "prompts_sha256": "def", "examples": 32, "users": 8,
               "arguments": {"split": "test", "ks": "[10]", "num_beams": "10"}}
    for model in ("flower", "cflower"):
        path = tmp_path / model
        path.mkdir()
        (path / "summary.json").write_text(json.dumps(summary))
        frame = pd.DataFrame({
            "example_index": range(32), "user_id": np.repeat(np.arange(8), 4),
            "target_item_id": [1, 2, 3, 4] * 8, "target_group": "warm", "cold_source": "",
        })
        for mode in ("free", "constrained"):
            hits = frame.target_item_id.gt(2).astype(float) * (model == "cflower")
            frame[f"{mode}_hr@10"] = hits
            frame[f"{mode}_ndcg@10"] = hits
            frame[f"{mode}_arp@10"] = 5.
            frame[f"{mode}_arp_valid@10"] = 5.
            frame[f"{mode}_invalid"] = 0
        if model == "cflower":
            frame.loc[0, ["free_arp_valid@10", "free_arp@10", "free_invalid"]] = [np.nan, 0., 10]
            frame = frame.iloc[::-1]
            catalog = catalog.iloc[::-1]
        frame.to_csv(path / "examples.csv", index=False)
        catalog.to_csv(path / "catalog_tokens.csv.gz", index=False)
    return tmp_path / "flower", tmp_path / "cflower"


def test_report_from_test_folders(pair, tmp_path):
    out = tmp_path / "analysis"
    args = parse_args(["--flower", str(pair[0]), "--cflower", str(pair[1]), "--samples", "100",
                       "--output-dir", str(out), "--no-plots"])
    run(args)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["status"] == "supported"
    assert summary["users"] == 8 and summary["catalog_items"] == 4
    assert "NDCG@10" in (out / "report.md").read_text()
    examples = pd.read_csv(out / "examples.csv")
    assert examples["delta_free_hr@10"].tolist() == [0, 0, 1, 1] * 8
    groups = pd.read_csv(out / "groups.csv")
    short = groups[(groups.feature == "token_length") & (groups.group == 1) & (groups["mode"] == "free")]
    assert short.loc[short.metric == "arp_valid@10", "examples"].item() == 15
    assert short.loc[short.metric == "arp@10", "examples"].item() == 16
    assert short.loc[short.metric == "invalid_rate@10", "delta"].item() == pytest.approx(1/16)
    for result in summary["primary_contrasts"]:
        if result["feature"] == "mean_unseen_branching":
            assert result["delta"] is None and result["groups"] == 1
        else:
            assert result["delta"] == result["low"] == result["high"] == 1
    with pytest.raises(ValueError, match="not empty"):
        run(args)


def test_headless_figures_with_constant_feature(pair, tmp_path, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    out = tmp_path / "figures"
    run(parse_args(["--subtb", str(pair[0]), "--csubtb", str(pair[1]),
                    "--samples", "100", "--output-dir", str(out)]))
    for name in ("quality", "popularity"):
        assert (out / f"{name}.png").read_bytes().startswith(b"\x89PNG")
        assert (out / f"{name}.pdf").read_bytes().startswith(b"%PDF")


@pytest.mark.parametrize("field,value", [
    ("catalog_sha256", "other"), ("prompts_sha256", "other"), ("split", "validation"),
    ("num_beams", "12"), ("examples", 31),
])
def test_pair_requires_matching_test_data(pair, field, value):
    path = pair[1] / "summary.json"
    summary = json.loads(path.read_text())
    container = summary if field in summary else summary["arguments"]
    container[field] = value
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError):
        load_pair(*pair, 10)


@pytest.mark.parametrize("column,value", [
    ("example_index", 0), ("target_item_id", 9), ("user_id", 1), ("target_group", "cold_test"),
    ("free_hr@10", np.nan), ("constrained_ndcg@10", 2.), ("train_count", 9), ("token_ids", "[3,99]"),
])
def test_pair_rejects_mismatched_rows_or_bad_metrics(pair, column, value):
    path = pair[1] / ("catalog_tokens.csv.gz" if column in ("train_count", "token_ids") else "examples.csv")
    frame = pd.read_csv(path)
    frame.loc[0, column] = value
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_pair(*pair, 10)


def test_ties_stay_together_even_when_quartiles_coincide():
    for values in ([1] * 99 + [2], [1] + [2] * 99):
        labels = quantile_groups(values, 4)
        assert np.array_equal(labels, values)


def _estimate(ids, length, warm, effect):
    examples = pd.DataFrame({"user_id": ids, "target_group": np.where(warm, "warm", "cold_test"),
                             "train_count": np.where(warm, 1, 0), **{f: length for f in FEATURES}})
    values = pd.DataFrame({"constrained_ndcg@10": effect})
    groups, contrasts = analyze_groups(examples, values * 0, values, bins=2, samples=400, seed=10)
    return (groups[groups.feature == "token_length"].set_index("group"),
            contrasts[contrasts.feature == "token_length"].set_index("adjustment"))


def test_bootstrap_keeps_user_observations_together_across_groups():
    # User 0 appears twice on each side, all other users once. Within every
    # user the difference between the sides is exactly 0.25.
    ids = [0, 0, 1, 2, 3, 4]
    gains = np.array([.5, .5, 0., 0., 0., 0.])
    groups, contrasts = _estimate(ids * 2, [1] * 6 + [2] * 6, [True] * 12,
                                 np.r_[gains, gains + .25])
    assert groups.loc[1, "delta"] == pytest.approx(1 / 6)
    assert groups.loc[1, "users"] == 5
    assert groups.loc[1, "low"] < groups.loc[1, "high"]
    np.testing.assert_allclose(contrasts[["delta", "low", "high"]], .25)


def test_popularity_adjustment_and_missing_common_support():
    # Only the warm share changes between groups. Within each stratum the effect is constant.
    warm = [True] * 4 + [False] * 12 + [True] * 12 + [False] * 4
    _, contrasts = _estimate(range(32), [1] * 16 + [2] * 16, warm, np.array(warm, float))
    assert contrasts.loc["none", "delta"] == .5
    assert contrasts.loc["popularity_status", "delta"] == 0
    assert contrasts.loc["popularity_status", "coverage"] == 1
    _, disjoint = _estimate(range(8), [1] * 4 + [2] * 4, [True] * 4 + [False] * 4, range(8))
    assert pd.isna(disjoint.loc["popularity_status", "delta"])
    assert disjoint.loc["popularity_status", "coverage"] == 0
