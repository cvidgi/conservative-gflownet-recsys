import json
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_h3 import compare
from scripts.evaluate_h1_h2 import summarize


def examples():
    return pd.DataFrame({
        "example_index": [3, 5, 6, 8], "user_id": [2, 1, 2, 2], "target_item_id": [1, 2, 3, 4],
        "target_group": ["warm", "cold_validation", "cold_test", "cold_test"],
        "cold_source": ["", "natural", "natural", "holdout"],
        "constrained_ndcg@10": [1., 1., 0., 0.],
    })


def test_slices_and_coverage():
    frame = examples()
    frame["free_invalid"] = [5, 0, 3, 0]
    frame["constrained_invalid"] = 0
    frame["catalog_ndcg@10"] = [1., None, None, None]
    catalog = pd.DataFrame({"item_id": [1, 2, 3, 4, 5],
                            "item_group": list(frame.target_group) + ["cold_test"],
                            "cold_source": list(frame.cold_source) + ["natural"]})
    summary = summarize(frame, catalog, {"free": {10: {1, 3}}, "constrained": {10: {1, 3, 4}}})
    json.dumps(summary, allow_nan=False)
    assert summary["by_target_group"]["warm"]["constrained_ndcg@10"] == 1
    assert summary["invalid_rate"]["free"] == .2
    sources = summary["slices"]["cold_test"]["by_cold_source"]
    assert sources["natural"]["coverage"]["free@10"] == .5
    assert sources["holdout"]["coverage"]["constrained@10"] == 1
    assert sources["natural"]["counts"]["catalog_ndcg@10"] == 0


def write_eval(path, frame, rate, split="test", prompts="abc"):
    path.mkdir()
    frame.to_csv(path / "examples.csv", index=False)
    summary = {"examples": len(frame), "arguments": {"split": split}, "invalid_rate": {"free": rate},
               "prompts_sha256": prompts}
    (path / "summary.json").write_text(json.dumps(summary))
    return path


@pytest.mark.parametrize("rate,passes", [(.2, True), (.21, False)])
def test_compares_only_new_cold_items_and_checks_overall_invalid(tmp_path, rate, passes):
    rows = examples()
    baseline = write_eval(tmp_path / "baseline", rows, .19)
    rows["constrained_ndcg@10"] = [0., 0., 0., 1.]
    candidate = write_eval(tmp_path / "candidate", rows.iloc[::-1], rate)
    report = compare(baseline, candidate, samples=10)
    json.dumps(report, allow_nan=False)
    assert report["meets_h3"] is passes
    assert report["cold"]["examples"] == 2 and report["cold"]["users"] == 1
    assert report["cold"]["delta"] == report["cold"]["low"] == report["cold"]["high"] == .5
    assert report["by_cold_source"]["holdout"]["delta"] == 1


def test_missing_cold_group_and_mismatched_pairs(tmp_path):
    rows = examples().iloc[:2].copy()
    baseline = write_eval(tmp_path / "baseline", rows, 0.)
    report = compare(baseline, baseline)
    assert report["cold"] is None and report["meets_h3"] is None
    validation = write_eval(tmp_path / "validation", rows, 0., split="validation")
    assert compare(validation, validation)["cold"]["examples"] == 1
    with pytest.raises(ValueError, match="same split"):
        compare(baseline, validation)
    with pytest.raises(ValueError, match="prompts"):
        compare(baseline, write_eval(tmp_path / "new_context", rows, 0., prompts="other"))
    rows.loc[0, "user_id"] = 100
    with pytest.raises(ValueError, match="same examples"):
        compare(baseline, write_eval(tmp_path / "bad", rows, 0.))
