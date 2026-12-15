import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_h3 import commands, parse_args, run_dir
from scripts import import_tensorboard
from training import events


def test_tensorboard_run_per_alpha_and_disable_flags():
    args = parse_args(["--alphas", "1", "0.1"])
    train, evaluate, train2, evaluate2, _ = commands(args)
    for cmd, ev, alpha in [(train, evaluate, 1.), (train2, evaluate2, .1)]:
        assert "--tensorboard" in cmd
        assert ev[ev.index("--tensorboard-dir") + 1] == run_dir(args, alpha) / "tensorboard"
    train, evaluate = commands(parse_args(["--alphas", "0.1", "--no-tensorboard"]))
    assert "--no-tensorboard" in train and "--tensorboard-dir" not in evaluate
    bench, = commands(parse_args(["--alphas", "0.1", "--tensorboard", "--benchmark-steps", "2"]))
    assert "--no-tensorboard" in bench


def test_interval_losses_weighted_by_tokens_and_examples(monkeypatch):
    monkeypatch.setattr(events, "monotonic", iter([0, 2, 3]).__next__)
    window = events.TrainingWindow()
    window.examples = 4
    window.record({"sft_loss": 2., "flow_loss": 8.}, tokens=10, flow_examples=4)
    window.examples += 1
    stats = {"sft_loss": 1.8, "flow_loss": 7.}
    window.record(stats, tokens=15, flow_examples=5)
    assert stats["interval_sft_loss"] == pytest.approx((1.8 * 15 - 2 * 10) / 5)
    assert stats["interval_flow_loss"] == pytest.approx(7 * 5 - 8 * 4)
    assert stats["examples_per_second"] == 1


def test_best_checkpoint_metrics_do_not_replace_later_epoch_values(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    with events.open_writer(tmp_path) as writer:
        events.log_epoch(writer, {"global_step": 8, "validation_constrained_ndcg@10": .2})
    summary = {
        "invalid_rate": {"free": .3, "constrained": 0.},
        "means": {"constrained_ndcg@10": .5},
        "by_target_group": {"cold_validation": {"constrained_ndcg@10": .6},
                            "cold_test": {"constrained_ndcg@10": .4}},
    }
    with events.open_writer(tmp_path) as writer:
        events.log_evaluation(writer, summary, "test", 4)
    logs = EventAccumulator(str(tmp_path)).Reload()
    assert logs.Scalars("validation/constrained_ndcg@10")[0].step == 8
    assert logs.Scalars("best/test/free_invalid_rate")[0].step == 4
    assert logs.Scalars("best/test/cold_test/constrained_ndcg@10")[0].value == pytest.approx(.4)
    assert "best/test/cold_validation/constrained_ndcg@10" not in logs.Tags()["scalars"]


def test_import_follows_partial_lines_without_repeating_history(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    steps = tmp_path / "steps.jsonl"
    steps.write_text('{"step": 1, "sft_loss": 2}\n{"step": 2, ')
    history = tmp_path / "history.json"
    history.write_text('[{"epoch": 1, "global_step": 1, "validation_sft_loss": 1.5}]')
    (tmp_path / "best").mkdir()
    (tmp_path / "best/training_config.json").write_text('{"global_step": 1}')

    def update(_):
        if (tmp_path / "validation").exists():
            raise KeyboardInterrupt
        with steps.open("a") as out:
            out.write('"sft_loss": 1}\n')
        (tmp_path / "validation").mkdir()
        (tmp_path / "validation/summary.json").write_text(json.dumps({
            "invalid_rate": {"free": .5}, "means": {}, "by_target_group": {},
        }))

    monkeypatch.setattr(import_tensorboard, "sleep", update)
    monkeypatch.setattr(sys, "argv", ["import_tensorboard.py", str(tmp_path), "--follow"])
    import_tensorboard.main()
    log = EventAccumulator(str(tmp_path / "tensorboard")).Reload()
    assert [pt.step for pt in log.Scalars("train/sft_loss")] == [1, 2]
    assert [pt.step for pt in log.Scalars("validation/sft_loss")] == [1]
    assert log.Scalars("best/validation/free_invalid_rate")[0].step == 1
    with pytest.raises(SystemExit):
        import_tensorboard.main()
