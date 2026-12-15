#!/usr/bin/env python3
"""Import an older run's JSON logs without starting training or loading the model."""

import argparse
import json
from pathlib import Path
import sys
from time import sleep


def import_run(run, writer, *, follow=False):
    from training import events

    def read_json(path):
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            if not follow:
                raise
            return None  # The trainer may still be writing this file.

    last_epoch = 0
    pending = {"validation", "test"}
    with (run / "steps.jsonl").open(encoding="utf-8") as steps:
        while True:
            while True:
                position = steps.tell()
                line = steps.readline()
                if not line or (follow and not line.endswith("\n")):
                    steps.seek(position)
                    break
                events.log_step(writer, json.loads(line))
            for record in read_json(run / "history.json") or []:
                if record["epoch"] > last_epoch:
                    events.log_epoch(writer, record)
                    last_epoch = record["epoch"]
            for split in sorted(pending):
                summary = read_json(run / split / "summary.json")
                if summary is not None:
                    events.log_evaluation(writer, summary, split, events.checkpoint_step(run / "best"))
                    pending.remove(split)
            writer.flush()
            if not follow:
                return
            sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Single run directory containing steps.jsonl.")
    parser.add_argument("--follow", action="store_true", help="Keep reading new records until Ctrl+C.")
    parser.add_argument("--output-dir", type=Path, help="New event directory. Defaults to <run>/tensorboard.")
    args = parser.parse_args()
    if not (args.run / "steps.jsonl").is_file():
        parser.error("Choose a run with steps.jsonl after the first training update.")
    destination = args.output_dir or args.run / "tensorboard"
    if destination.exists():
        parser.error(f"{destination} already exists. Use TensorBoard directly or choose a fresh --output-dir.")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training.events import open_writer

    try:
        with open_writer(destination) as writer:
            import_run(args.run, writer, follow=args.follow)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
